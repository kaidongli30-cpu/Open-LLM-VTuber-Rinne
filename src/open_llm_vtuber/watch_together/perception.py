"""Look-ahead perception: what happens in each 45-second slice of the video.

Slices sit on a fixed grid (slice k = [45k, 45k+45) seconds). Each slice is
cut into a small proxy with ffmpeg, sent to relay Gemini once, and the JSON
result is cached per video fingerprint, so watching a film again costs
nothing. Only one request runs at a time.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Awaitable, Callable
from urllib.parse import quote

import httpx
from loguru import logger

from ..prompt_locale import localized_text
from ..reply_language import normalize_reply_language, prose_character_limit
from ..video_analysis import (
    _MODEL_PATTERN,
    VideoAnalysisError,
    VideoAnalyzerSettings,
    _is_usable_api_key,
    _native_base_url,
)
from .settings import (
    PERCEPTION_RETRY_MAX,
    PERCEPTION_RETRY_GAP_SECONDS,
    PERCEPTION_RETRY_MARGIN_SECONDS,
)
from .usage import UsageLedger, gemini_rmb, gemini_usage_tokens, gemini_worst_rmb

PROMPT = """你在帮一位陪人看剧的伙伴，按时间记下视频里发生了什么。片段来自《{title}》，约 {dur} 秒，片段开头是全片 {start}。
已知人物：{cast}
前情（最近几段）：{story}
请只根据画面、字幕和声音，只输出一个 JSON 对象，不要别的文字：
{{"clip_summary": "不超过60字", "moments": [{{"t": 片段内第几秒（整数）, "what": "不超过40字：谁做了什么、说了什么要点", "mood": "搞笑/紧张/感人/温馨/吓人/尴尬/悬疑/平淡 选一个", "react": 0到3的整数，普通观众此刻有多想出声}}], "new_cast": [{{"name": "字幕或台词里的叫法", "desc": "不超过15字的外貌或身份"}}], "dialogue_gist": "不超过80字：台词要点"}}
最多 6 个时刻。认不出名字就用外貌描述；看不清或听不清就写“不确定”，不要编。"""
_PROMPT_EN = """You are helping a companion watch a show with someone. Record what happens in the video in chronological order. This clip is from “{title}”, lasts about {dur} seconds, and begins at {start} in the full video.
Known characters: {cast}
Previously (the last few clips): {story}
Use only what you can see in the video and subtitles or hear in the audio. Output one JSON object in English with no extra text:
{{"clip_summary": "up to 180 characters", "moments": [{{"t": seconds from the start of this clip (integer), "what": "up to 120 characters: who did what and the key things they said", "mood": "choose one: funny/tense/moving/heartwarming/scary/awkward/suspenseful/uneventful", "react": an integer from 0 to 3 for how much a typical viewer would want to react aloud at this moment}}], "new_cast": [{{"name": "the name used in subtitles or dialogue", "desc": "up to 45 characters describing appearance or identity"}}], "dialogue_gist": "up to 240 characters: key points of the dialogue"}}
Include at most 6 moments. Use a description of the person's appearance if you cannot identify their name. If you cannot see or hear something clearly, write “uncertain” without inventing details."""

_PROMPT_JA = """一緒に作品を見る相手を手伝うため、動画で起きたことを時系列で記録してください。この区間は『{title}』の映像で、長さは約{dur}秒、全編の{start}から始まります。
分かっている登場人物：{cast}
これまでのあらすじ（直近の数区間）：{story}
映像、字幕、音声だけを根拠に、日本語でJSONオブジェクトを一つだけ出力してください。ほかの文章は付けないでください：
{{"clip_summary": "60字以内", "moments": [{{"t": この区間の先頭からの秒数（整数）, "what": "40字以内。誰が何をしたか、何を言ったかの要点", "mood": "おかしい／緊迫／感動的／心温まる／怖い／気まずい／先が気になる／穏やか から一つ選ぶ", "react": 普通の視聴者がこの瞬間にどれほど声を出したくなるかを示す0〜3の整数}}], "new_cast": [{{"name": "字幕や台詞での呼び名", "desc": "外見や素性を15字以内で説明"}}], "dialogue_gist": "80字以内。台詞の要点"}}
場面は最大6件です。名前が分からなければ外見で説明してください。見えにくい、または聞き取れない内容は「不確か」と書き、作り足さないでください。"""

# Keep the record's mood values compatible with existing cache and reflex consumers.
_MOOD_LABELS = {
    "搞笑": ("funny", "おかしい"),
    "紧张": ("tense", "緊迫"),
    "感人": ("moving", "感動的"),
    "温馨": ("heartwarming", "心温まる"),
    "吓人": ("scary", "怖い"),
    "尴尬": ("awkward", "気まずい"),
    "悬疑": ("suspenseful", "先が気になる"),
    "平淡": ("uneventful", "穏やか"),
}
_MOOD_CODES = {
    label: code for code, labels in _MOOD_LABELS.items() for label in labels
}


PROMPT_VERSION = "watch-perception-v1"
RECORD_VERSION = 1

OPENING_STORY = "这是开头"
SKIPPED_STORY = "（前面跳过了一段）"
NO_CAST = "暂无"
MAX_CAST = 12
STORY_SLICES = 3
RETRY_WAITS = (0, 4, 10)
MAX_ATTEMPT_SECONDS = 90.0
UNCERTAIN = "不确定"


def mmss(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    if total >= 3600:
        return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"
    return f"{total // 60:02d}:{total % 60:02d}"


def parse_mmss(text: Any) -> float | None:
    """Accept ``mm:ss`` and ``h:mm:ss`` (also bare seconds)."""

    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text) if math.isfinite(float(text)) else None
    value = str(text or "").strip()
    if re.fullmatch(r"\d+(\.\d+)?", value):
        return float(value)
    match = re.fullmatch(r"(?:(\d+):)?(\d{1,3}):(\d{1,2}(?:\.\d+)?)", value)
    if not match:
        return None
    hours = int(match[1] or 0)
    minutes = int(match[2])
    seconds = float(match[3])
    if seconds >= 60 or (match[1] and minutes >= 60):
        return None
    return hours * 3600 + minutes * 60 + seconds


@dataclass(frozen=True)
class VideoFile:
    path: str
    size: int
    mtime_ns: int
    duration_s: float

    @classmethod
    def from_path(cls, path: str, duration_s: float) -> "VideoFile":
        stat = os.stat(path)
        return cls(
            path=str(path),
            size=int(stat.st_size),
            mtime_ns=int(stat.st_mtime_ns),
            duration_s=float(duration_s),
        )

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def title(self) -> str:
        return Path(self.path).stem

    @property
    def fingerprint(self) -> str:
        identity = f"{self.path}\n{self.size}\n{self.mtime_ns}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def slice_count(duration_s: float, slice_seconds: float = 45.0) -> int:
    """Slices k with 45k < duration − 1 (a final sliver under 1 s is skipped)."""

    if duration_s <= 1.0:
        return 0
    return math.ceil((duration_s - 1.0) / slice_seconds)


def slice_bounds(index: int, duration_s: float, slice_seconds: float = 45.0):
    start = index * slice_seconds
    return start, max(0.0, min(slice_seconds, duration_s - start))


class PerceptionCache:
    def __init__(self, root: Path, *, language: object = "zh") -> None:
        self.root = Path(root)
        self.language = normalize_reply_language(language)

    def path(self, video: VideoFile, index: int, model: str) -> Path:
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
        directory = self.root / video.fingerprint
        if self.language != "zh":
            directory /= self.language
        return directory / f"{index:05d}_{PROMPT_VERSION}_{safe_model}.json"

    def load(self, video: VideoFile, index: int, model: str) -> dict | None:
        path = self.path(video, index, model)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            not isinstance(record, dict)
            or record.get("status") != "ok"
            or record.get("index") != index
            or record.get("prompt_version") != PROMPT_VERSION
        ):
            return None
        return record

    def save(self, video: VideoFile, index: int, model: str, record: dict) -> None:
        path = self.path(video, index, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        os.replace(temporary, path)


class GeminiError(Exception):
    """``maybe_charged``: the relay may have billed it; ``usage`` when known."""

    def __init__(
        self, code: str, *, maybe_charged: bool = False, usage: dict | None = None
    ) -> None:
        super().__init__(code)
        self.code = code
        self.maybe_charged = maybe_charged
        self.usage = usage or {}


@dataclass(frozen=True)
class GeminiReply:
    text: str
    usage: dict
    seconds: float


def _reply_text(payload: dict) -> tuple[str, dict]:
    usage = payload.get("usageMetadata") or {}
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise GeminiError("no_candidate", maybe_charged=True, usage=usage)
    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    finish = str(candidate.get("finishReason") or "").upper()
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(
        str(part.get("text") or "")
        for part in parts
        if isinstance(part, dict) and not part.get("thought")
    ).strip()
    if finish != "STOP":
        code = "finish_" + (re.sub(r"[^A-Z0-9_]", "_", finish) or "MISSING")
        raise GeminiError(code, maybe_charged=True, usage=usage)
    if not text:
        raise GeminiError("empty_text", maybe_charged=True, usage=usage)
    return text, usage


class GeminiClient:
    """Relay Gemini ``generateContent`` with the media-analysis settings."""

    def __init__(
        self,
        settings: VideoAnalyzerSettings,
        *,
        http_client: httpx.AsyncClient | None = None,
        attempt_timeout: float = MAX_ATTEMPT_SECONDS,
    ) -> None:
        if not _is_usable_api_key(settings.api_key):
            raise GeminiError("missing_api_key")
        try:
            self._base = _native_base_url(settings.base_url)
        except VideoAnalysisError as exc:
            raise GeminiError("invalid_base_url") from exc
        self._key = settings.api_key
        self._timeout = min(float(settings.timeout_seconds), attempt_timeout)
        self._client = http_client
        self.last_usage: dict = {}

    async def generate(
        self,
        model: str,
        parts: list[dict],
        *,
        max_output_tokens: int = 4096,
        thinking_level: str | None = "low",
    ) -> GeminiReply:
        if not model or not _MODEL_PATTERN.fullmatch(model):
            raise GeminiError("invalid_model")
        config: dict[str, Any] = {"maxOutputTokens": max_output_tokens}
        if thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": thinking_level}
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": config,
        }
        endpoint = (
            f"{self._base}/v1beta/models/{quote(model, safe='-_.')}:generateContent"
        )
        client = self._client
        owns = client is None
        if owns:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=20.0)
            )
        started = time.perf_counter()
        try:
            response = await client.post(
                endpoint, headers={"x-goog-api-key": self._key}, json=payload
            )
        except httpx.TimeoutException as exc:
            raise GeminiError("timeout", maybe_charged=True) from exc
        except httpx.HTTPError as exc:
            raise GeminiError("connection_error") from exc
        finally:
            if owns:
                await client.aclose()
        if response.status_code != 200:
            raise GeminiError(f"http_{response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise GeminiError("invalid_json", maybe_charged=True) from exc
        text, usage = _reply_text(body if isinstance(body, dict) else {})
        return GeminiReply(
            text=text, usage=usage, seconds=time.perf_counter() - started
        )


def parse_slice_reply(
    text: str, start: float, duration: float, *, language: object = "zh"
) -> dict | None:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    language = normalize_reply_language(language)
    moments = []
    for item in data.get("moments") or []:
        if not isinstance(item, dict):
            continue
        offset = parse_mmss(item.get("t"))
        if offset is None:
            continue
        offset = max(0.0, min(duration, offset))
        try:
            react = int(item.get("react") or 0)
        except (TypeError, ValueError):
            react = 0
        mood = str(item.get("mood") or "").strip()
        if language != "zh":
            mood = _MOOD_CODES.get(mood.casefold(), mood)
        moments.append(
            dict(
                t=round(start + offset, 1),
                what=str(item.get("what") or "").strip(),
                mood=mood,
                react=max(0, min(3, react)),
            )
        )
    cast = []
    desc_limit = prose_character_limit(15, language)
    unknown_names = (
        {UNCERTAIN} if language == "zh" else {UNCERTAIN, "uncertain", "不確か"}
    )
    for item in data.get("new_cast") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name and name.casefold() not in unknown_names:
            cast.append(dict(name=name, desc=str(item.get("desc") or "")[:desc_limit]))
    return dict(
        clip_summary=str(data.get("clip_summary") or "").strip(),
        moments=sorted(moments, key=lambda m: m["t"]),
        new_cast=cast,
        dialogue_gist=str(data.get("dialogue_gist") or "").strip(),
    )


async def make_proxy(source: str, start: float, duration: float, destination: Path):
    """The research proxy: 480p, 4 fps, CRF 30, mono AAC 48k, faststart."""

    process = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source),
        "-t",
        f"{duration:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        "scale=-2:480,fps=4",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "30",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "1",
        "-b:a",
        "48k",
        "-movflags",
        "+faststart",
        str(destination),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await process.wait()
    if process.returncode != 0 or not Path(destination).is_file():
        raise RuntimeError(f"ffmpeg_exit_{process.returncode}")


class Perceiver:
    """Perceives slices ahead of the playhead, one request at a time."""

    def __init__(
        self,
        video: VideoFile,
        *,
        gemini: GeminiClient,
        cache: PerceptionCache,
        ledger: UsageLedger,
        primary_model: str,
        fallback_model: str = "",
        proxy_dir: Path,
        proxy_maker: Callable[..., Awaitable[None]] = make_proxy,
        speech_finder=None,
        audio_extractor: Callable[..., Awaitable[Any]] | None = None,
        speech_unavailable_reason: str = "",
        slice_seconds: float = 45.0,
        look_ahead_seconds: float = 240.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], datetime] = datetime.now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.video = video
        self.gemini = gemini
        self.cache = cache
        self.ledger = ledger
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.proxy_dir = Path(proxy_dir)
        self.proxy_maker = proxy_maker
        self.speech_finder = speech_finder
        self.audio_extractor = audio_extractor
        self.speech_unavailable_reason = speech_unavailable_reason or (
            "" if speech_finder else "speech_finder_unavailable"
        )
        self.slice_seconds = float(slice_seconds)
        self.look_ahead_seconds = float(look_ahead_seconds)
        self.sleep = sleep
        self.now = now
        self.monotonic = monotonic
        self.perception_retries = 0
        self.perception_recovered = 0
        self._retry_rounds: dict[int, int] = {}
        self._last_failure: dict[int, float] = {}
        self.records: dict[int, dict] = {}
        self.cap_reached = False
        self.spent_rmb = 0.0
        self._lock = asyncio.Lock()

    @property
    def count(self) -> int:
        return slice_count(self.video.duration_s, self.slice_seconds)

    def slice_of(self, position_s: float) -> int:
        return max(0, int(position_s // self.slice_seconds))

    def known(self, index: int) -> dict | None:
        return self.records.get(index)

    def ok(self, index: int) -> dict | None:
        record = self.records.get(index)
        return record if record and record.get("status") == "ok" else None

    def cast_before(self, index: int) -> dict[str, str]:
        cast: dict[str, str] = {}
        for key in sorted(k for k in self.records if k < index):
            for item in (self.ok(key) or {}).get("new_cast") or []:
                cast.setdefault(item["name"], item.get("desc", ""))
        return cast

    def cast_text(self, index: int) -> str:
        cast = list(self.cast_before(index).items())[:MAX_CAST]
        language = self.cache.language
        separator = localized_text(language, "；", "; ", "、")
        return separator.join(
            localized_text(language, f"{name}（{desc}）", f"{name} ({desc})", f"{name}（{desc}）")
            for name, desc in cast
        ) or localized_text(language, NO_CAST, "None yet", "まだ分かっていません")

    def story_text(self, index: int) -> str:
        earlier = [k for k in sorted(self.records) if k < index and self.ok(k)]
        story = [
            f"[{mmss(self.records[k]['start'])}] {self.records[k]['clip_summary']}"
            for k in earlier[-STORY_SLICES:]
            if self.records[k].get("clip_summary")
        ]
        if index > 0 and not self.ok(index - 1):
            story.append(localized_text(
                self.cache.language, SKIPPED_STORY,
                "(Part of the video was skipped earlier.)", "（この前の区間は飛ばしました。）",
            ))
        return " / ".join(story) or localized_text(
            self.cache.language, OPENING_STORY, "This is the opening.", "ここから始まります。"
        )

    def prompt(self, index: int) -> str:
        start, duration = slice_bounds(index, self.video.duration_s, self.slice_seconds)
        return localized_text(self.cache.language, PROMPT, _PROMPT_EN, _PROMPT_JA).format(
            title=self.video.title,
            dur=int(round(duration)),
            start=mmss(start),
            cast=self.cast_text(index),
            story=self.story_text(index),
        )

    def next_needed(self, position_s: float) -> int | None:
        if self.cap_reached:
            return None
        first = self.slice_of(position_s)
        last = min(
            self.count - 1,
            int((position_s + self.look_ahead_seconds) // self.slice_seconds),
        )
        for index in range(first, last + 1):
            if index not in self.records:
                return index
        for index in range(first, last + 1):
            if self._retry_ready(index, position_s):
                return index
        return None

    def _retry_ready(self, index: int, position_s: float) -> bool:
        record = self.records.get(index)
        if not record or record.get("status") != "missing":
            return False
        start, duration = slice_bounds(index, self.video.duration_s, self.slice_seconds)
        failed_at = self._last_failure.get(index)
        return (
            start + duration - position_s > PERCEPTION_RETRY_MARGIN_SECONDS
            and self._retry_rounds.get(index, 0) < PERCEPTION_RETRY_MAX
            and failed_at is not None
            and self.monotonic() - failed_at >= PERCEPTION_RETRY_GAP_SECONDS
        )

    async def step(self, position_s: float) -> bool:
        """Perceive the next missing slice ahead of ``position_s``, if any."""

        # Select under the same lock as the request: concurrent ticks must not
        # queue duplicate retries based on a stale missing record.
        async with self._lock:
            index = self.next_needed(position_s)
            if index is None:
                return False
            await self._perceive_locked(index, retry=index in self.records)
            return True

    def _cap_blocks(self, model: str) -> bool:
        if self.ledger.would_exceed(gemini_worst_rmb(model), self.now()):
            self.cap_reached = True
            return True
        return False

    async def perceive(self, index: int) -> dict | None:
        async with self._lock:
            return await self._perceive_locked(index)

    async def _perceive_locked(self, index: int, *, retry: bool = False) -> dict | None:
        if index in self.records and not retry:
            return self.records[index]
        cached = self.cache.load(self.video, index, self.primary_model)
        if cached is not None:
            self.records[index] = cached
            return cached
        if self._cap_blocks(self.primary_model):
            return None
        if retry:
            self._retry_rounds[index] = self._retry_rounds.get(index, 0) + 1
            self.perception_retries += 1
        record = await self._request(index)
        if record is None:
            return None
        if record["status"] == "ok":
            self.cache.save(self.video, index, self.primary_model, record)
            if retry:
                self.perception_recovered += 1
                logger.info("[陪看] 补看到了：slice={}", index)
            self._last_failure.pop(index, None)
        else:
            self._last_failure[index] = self.monotonic()
            if retry:
                logger.info(
                    "[陪看] 补看仍没看到：slice={}，round={}，failed_at={}",
                    index,
                    self._retry_rounds[index],
                    self.now().isoformat(timespec="seconds"),
                )
        self.records[index] = record
        return record

    async def _request(self, index: int) -> dict | None:
        start, duration = slice_bounds(index, self.video.duration_s, self.slice_seconds)
        prompt = self.prompt(index)
        self.proxy_dir.mkdir(parents=True, exist_ok=True)
        proxy = self.proxy_dir / f"{self.video.fingerprint[:16]}_{index:05d}.mp4"
        try:
            try:
                await self.proxy_maker(self.video.path, start, duration, proxy)
                clip = proxy.read_bytes()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[陪看] 小副本没做出来：slice={}，{}", index, type(exc).__name__
                )
                return self._missing(index, start, duration, "proxy_failed")
            parts = [
                {
                    "inline_data": {
                        "mime_type": "video/mp4",
                        "data": base64.b64encode(clip).decode("ascii"),
                    }
                },
                {"text": prompt},
            ]
            attempts = [(self.primary_model, wait) for wait in RETRY_WAITS]
            if self.fallback_model and self.fallback_model != self.primary_model:
                attempts.append((self.fallback_model, 0))
            reasons = []
            for model, wait in attempts:
                if wait:
                    await self.sleep(wait)
                if self._cap_blocks(model):
                    return None
                try:
                    reply = await self.gemini.generate(model, parts)
                except GeminiError as exc:
                    reasons.append(exc.code)
                    used_in, used_out = gemini_usage_tokens(exc.usage)
                    if exc.usage:
                        rmb, estimated = gemini_rmb(model, used_in, used_out), False
                    elif exc.maybe_charged:
                        rmb, estimated = gemini_worst_rmb(model), True
                    else:
                        rmb, estimated = 0.0, False
                    self._charge(
                        model,
                        rmb,
                        dict(prompt=used_in, output=used_out),
                        None,
                        exc.code,
                        estimated=estimated,
                    )
                    continue
                prompt_tokens, output_tokens = gemini_usage_tokens(reply.usage)
                if reply.usage:
                    rmb, estimated = (
                        gemini_rmb(model, prompt_tokens, output_tokens),
                        False,
                    )
                else:
                    rmb, estimated = gemini_worst_rmb(model), True
                parsed = parse_slice_reply(
                    reply.text, start, duration, language=self.cache.language
                )
                self._charge(
                    model,
                    rmb,
                    dict(prompt=prompt_tokens, output=output_tokens),
                    reply.seconds,
                    "ok" if parsed else "unparsed",
                    estimated=estimated,
                )
                if parsed is None:
                    reasons.append("unparsed")
                    continue
                speech, speech_status = await self._speech(start, duration)
                return dict(
                    version=RECORD_VERSION,
                    prompt_version=PROMPT_VERSION,
                    model=self.primary_model,
                    answered_by=model,
                    index=index,
                    start=start,
                    duration=duration,
                    status="ok",
                    **parsed,
                    speech=speech,
                    speech_status=speech_status,
                    seconds=round(reply.seconds, 3),
                    attempts=len(reasons) + 1,
                    created_at=self.now().isoformat(timespec="seconds"),
                )
            logger.warning(
                "[陪看] 这一段没看到：slice={}，原因={}", index, ",".join(reasons)
            )
            return self._missing(index, start, duration, ",".join(reasons))
        finally:
            try:
                proxy.unlink(missing_ok=True)
            except OSError:
                pass

    def _missing(self, index: int, start: float, duration: float, reason: str) -> dict:
        return dict(
            version=RECORD_VERSION,
            index=index,
            start=start,
            duration=duration,
            status="missing",
            reason=reason,
        )

    def _charge(self, model, rmb, tokens, seconds, result, *, estimated) -> None:
        self.spent_rmb += rmb
        self.ledger.record(
            kind="perception",
            model=model,
            route="relay_gemini",
            rmb=rmb,
            tokens=tokens,
            seconds=seconds,
            result=result,
            estimated=estimated,
            now=self.now(),
        )

    async def _speech(self, start: float, duration: float):
        if self.speech_finder is None or self.audio_extractor is None:
            return None, self.speech_unavailable_reason or "speech_finder_unavailable"
        try:
            audio = await self.audio_extractor(self.video.path, start, duration)
            segments = await asyncio.to_thread(
                self.speech_finder.speech_segments, audio
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("[陪看] 这一段没找人声：{}", type(exc).__name__)
            return None, "speech_failed:" + type(exc).__name__
        return [
            [round(start + begin, 2), round(start + end, 2)] for begin, end in segments
        ], "ok"
