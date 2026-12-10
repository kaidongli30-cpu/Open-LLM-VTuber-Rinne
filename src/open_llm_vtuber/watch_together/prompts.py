"""Fixed watch-together texts, request blocks and reply parsing (MON-98).

Every constant below is registered in ``official_route.program_text`` so the
official gate treats it as a fixed program line. Variable lines are separate
text blocks: each one is checked on its own and a repeated line reuses its
check record.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Iterable, Sequence

from .perception import mmss, parse_mmss

WATCH_DECISION_HEADER = """【一起看】
（这一次只输出一个 JSON 对象，不用聊天回复。）
你正和 用户 一起看片子，你们都是第一次看。就算你觉得自己知道这部作品，也当作第一次看，不要说出还没演到的情节；只根据下面写到的内容说话，不要编造没出现的细节。
看的时候你话不多，一集大概说八九句，留给你最想跟 用户 说的瞬间。开口机会大约每两分半钟多一次，最多攒三次；这一段没有特别触动你的瞬间，就把机会留到后面。
像一个会欣赏作品的观众那样看：剧里的人招人讨厌、做了坏事，是作品有意这样塑造的，你看在眼里就好，不用骂他，也不用替谁打抱不平；画面上明摆着的事也不用复述。想说的时候，说你自己真实的感受：气氛带给你的感觉、作品对现实生活的刻画、没想到的转折（吓到就说吓到，惊讶就说惊讶）。
开口选在一件事刚过去、或者一场戏刚结束换场的空当；紧张的戏演到一半时先别说，等它告一段落。突然吓人或意外的那一下，可以轻轻叫一声。
话要短，一般不超过二十个字，像靠在 用户 身边小声说的；只能说那一刻和之前已经看到的内容。
JSON 的格式：{"speak": true 或 false, "why": "不超过15字", "at": "mm:ss（开口才填：这一段里你开口的时刻，要在那件事发生之后，也不能早于最早时刻）", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry 之一（开口才填）", "line": "（开口才填）"}
以下是程序按画面整理的记录："""

WATCH_EVENT_HEADER = """【一起看】
（这一次只输出一个 JSON 对象，不用聊天回复。）
你正和 用户 一起看片子，你们都是第一次看。就算你觉得自己知道这部作品，也当作第一次看，不要说出还没演到的情节；只根据下面写到的内容说话，不要编造没出现的细节。
刚刚发生了一件事，你可以说一句，也可以不说；不想说，speak 就填 false。
像一个会欣赏作品的观众那样看：剧里的人招人讨厌、做了坏事，是作品有意这样塑造的，你看在眼里就好，不用骂他，也不用替谁打抱不平；画面上明摆着的事也不用复述。想说的时候，说你自己真实的感受：气氛带给你的感觉、作品对现实生活的刻画、没想到的转折（吓到就说吓到，惊讶就说惊讶）。
话要短，一般不超过二十个字，像靠在 用户 身边小声说的；只能说那一刻和之前已经看到的内容。
JSON 的格式：{"speak": true 或 false, "why": "不超过15字", "expression": "focused/neutral/confused/gentle/awkward/happy/worried/surprised/dissatisfaction/flustered/sad/embarrassed/shy/uneasy/angry 之一（开口才填）", "line": "（开口才填）"}
以下是程序按画面整理的记录："""

WATCH_EVENT_STARTED = "刚刚发生：用户 开始放了。"
WATCH_EVENT_PAUSED = "刚刚发生：用户 把画面暂停了。"
WATCH_EVENT_SEEK_FORWARD = "刚刚发生：用户 把进度往后拖了，中间那一段你们没看。"
WATCH_EVENT_SEEK_BACKWARD = "刚刚发生：用户 把进度往回拖了。"
WATCH_EVENT_ENDED = "刚刚发生：片子放完了。"

WATCH_CHAT_HEADER = """【一起看】
（你正和 用户 一起看片子。下面是程序按画面整理的记录，只供参考；回答 用户 说的话就好。）"""

WATCH_TICK_TEXT = "（用户 想和你一起看点什么，刚刚打开了“陪看”。）"

# Sent to Gemini only (never to the official route), so it is not registered.
SUMMARY_PROMPT = "下面是一段片子按时间整理的内容记录。用不超过 300 字概括看过的部分讲了什么，只写记录里有的，不要猜后面的情节。"

EVENT_LINES = {
    "start": WATCH_EVENT_STARTED,
    "pause": WATCH_EVENT_PAUSED,
    "seek_forward": WATCH_EVENT_SEEK_FORWARD,
    "seek_backward": WATCH_EVENT_SEEK_BACKWARD,
    "end": WATCH_EVENT_ENDED,
}

EXPRESSIONS = (
    "focused",
    "neutral",
    "confused",
    "gentle",
    "awkward",
    "happy",
    "worried",
    "surprised",
    "dissatisfaction",
    "flustered",
    "sad",
    "embarrassed",
    "shy",
    "uneasy",
    "angry",
)

FULL_SUMMARY_SLICES = 20
SHORT_SUMMARY_CHARS = 24
SAID_LINES = 3
LONG_LINE_CHARS = 40
MOVE_TOLERANCE_SECONDS = 10.0


@dataclass(frozen=True)
class Slice:
    """One perceived 45-second slice as the prompt needs it."""

    start: float
    summary: str = ""
    moments: tuple = ()
    gist: str = ""


def slices_from_records(records: Iterable[dict]) -> list[Slice]:
    result = []
    for record in records:
        if not record or record.get("status") != "ok":
            continue
        result.append(
            Slice(
                start=float(record.get("start", 0.0)),
                summary=str(record.get("clip_summary") or ""),
                moments=tuple(record.get("moments") or ()),
                gist=str(record.get("dialogue_gist") or ""),
            )
        )
    return sorted(result, key=lambda item: item.start)


def watched_lines(watched: Sequence[Slice]) -> list[str]:
    """Newest 20 summaries in full, earlier ones cut to 24 characters."""

    lines = []
    cut = len(watched) - FULL_SUMMARY_SLICES
    for i, item in enumerate(watched):
        summary = item.summary if i >= cut else item.summary[:SHORT_SUMMARY_CHARS]
        lines.append(f"[{mmss(item.start)}] {summary}")
    return lines or ["（刚开始）"]


def cast_line(cast: Sequence[tuple[str, str]]) -> str:
    text = "；".join(f"{name}（{desc}）" for name, desc in list(cast)[:12])
    return f"已知人物：{text or '暂无'}"


def said_text(said: Sequence[tuple[float, str]]) -> str:
    recent = list(said)[-SAID_LINES:]
    return "；".join(f"[{mmss(at)}] {line}" for at, line in recent) or "还没说过"


def upcoming_lines(window: Sequence[Slice]) -> list[str]:
    lines = []
    for item in window:
        for moment in item.moments:
            lines.append(
                f"- {mmss(float(moment.get('t', item.start)))}"
                f"（{moment.get('mood', '')}）{moment.get('what', '')}"
            )
        if item.gist:
            lines.append(f"台词要点（{mmss(item.start)}起）：{item.gist}")
    return lines or ["（这段没什么特别的）"]


def _record_lines(name: str, position: float, total: float, watched: Sequence[Slice]):
    return [
        f"文件名：{name}",
        f"现在放到：{mmss(position)}／{mmss(total)}",
        "到目前为止一起看过的：",
        *watched_lines(watched),
    ]


def decision_blocks(
    *,
    name: str,
    position: float,
    total: float,
    watched: Sequence[Slice],
    cast: Sequence[tuple[str, str]],
    said: Sequence[tuple[float, str]],
    before: Sequence[Slice],
    window: tuple[float, float],
    upcoming: Sequence[Slice],
    budget: int,
    earliest: float,
) -> list[str]:
    """The 90-second decision message: fixed header, then one block per line."""

    before_text = " / ".join(
        f"[{mmss(item.start)}] {item.summary}" for item in before if item.summary
    )
    return [
        WATCH_DECISION_HEADER,
        *_record_lines(name, position, total, watched),
        cast_line(cast),
        f"你刚才在这部片里说过的话：{said_text(said)}",
        f"这一段之前还会先演：{before_text or '无'}",
        f"接下来这一段（{mmss(window[0])}–{mmss(window[1])}）会依次出现：",
        *upcoming_lines(upcoming),
        f"剩下的开口机会：{budget} 次",
        f"这一段最早能开口的时刻：{mmss(earliest)}",
    ]


def event_blocks(
    *,
    event: str,
    name: str,
    position: float,
    total: float,
    watched: Sequence[Slice],
    cast: Sequence[tuple[str, str]],
    said: Sequence[tuple[float, str]],
    seek: tuple[float, float] | None = None,
) -> list[str]:
    """Start, pause, seek and end chances share one shorter message."""

    blocks = [
        WATCH_EVENT_HEADER,
        *_record_lines(name, position, total, watched),
        cast_line(cast),
        f"你刚才在这部片里说过的话：{said_text(said)}",
        EVENT_LINES[event],
    ]
    if seek is not None and event in ("seek_forward", "seek_backward"):
        blocks.append(f"从 {mmss(seek[0])} 拖到了 {mmss(seek[1])}")
    return blocks


def chat_blocks(
    *,
    name: str,
    playing: bool,
    position: float,
    total: float,
    recent: Sequence[Slice],
    said: Sequence[tuple[float, str]],
) -> list[str]:
    """Hidden block for the user's own chat turns while watching."""

    return [
        WATCH_CHAT_HEADER,
        f"文件名：{name}",
        f"现在：{'在放' if playing else '暂停中'}，放到 {mmss(position)}／{mmss(total)}",
        "最近三分钟演了：",
        *[f"[{mmss(item.start)}] {item.summary}" for item in recent if item.summary],
        f"你最近在这部片里说过的话：{said_text(said)}",
    ]


def tick_text(playing_name: str | None = None) -> str:
    if playing_name:
        return f"{WATCH_TICK_TEXT}\n（这会儿已经开始放了：{playing_name}）"
    return WATCH_TICK_TEXT


@dataclass(frozen=True)
class Reply:
    speak: bool
    why: str = ""
    at: float | None = None
    raw_at: str = ""
    expression: str = "neutral"
    line: str = ""
    problem: str = ""


_TAG = re.compile(r"\[([A-Za-z_]+)\]")


def _first_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text or ""):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_reply(text: str) -> Reply:
    """First JSON object in the reply; anything unusable means silence."""

    data = _first_object(text)
    if data is None:
        return Reply(speak=False, problem="no_json")
    line = str(data.get("line") or "").strip()
    expression = str(data.get("expression") or "").strip().lower()
    tags = [tag.lower() for tag in _TAG.findall(line)]
    if expression not in EXPRESSIONS:
        expression = next((tag for tag in tags if tag in EXPRESSIONS), "neutral")
    line = _TAG.sub("", line).strip()
    speak = data.get("speak") is True and bool(line)
    raw_at = str(data.get("at") or "").strip()
    problem = ""
    if speak and len(line) > LONG_LINE_CHARS:
        problem = "long_line"
    return Reply(
        speak=speak,
        why=str(data.get("why") or "").strip(),
        at=parse_mmss(raw_at) if raw_at else None,
        raw_at=raw_at,
        expression=expression if speak else "neutral",
        line=line if speak else "",
        problem=problem,
    )


def earliest_time(
    window_start: float,
    position: float,
    last_line: float | None,
    *,
    offset: float = 60.0,
    min_gap: float = 75.0,
) -> float:
    values = [window_start, position + offset]
    if last_line is not None:
        values.append(last_line + min_gap)
    return max(values)


def resolve_at(
    at: float | None, window: tuple[float, float], earliest: float
) -> tuple[float | None, str]:
    """Move a slightly early line to ``earliest``; drop anything else unusable."""

    if at is None:
        return None, "no_at"
    if at < earliest - MOVE_TOLERANCE_SECONDS:
        return None, "too_early"
    if at < earliest:
        at = earliest
    if at >= window[1]:
        return None, "outside_window"
    return at, ""


__all__ = [
    "EVENT_LINES",
    "EXPRESSIONS",
    "Reply",
    "SUMMARY_PROMPT",
    "Slice",
    "WATCH_CHAT_HEADER",
    "WATCH_DECISION_HEADER",
    "WATCH_EVENT_ENDED",
    "WATCH_EVENT_HEADER",
    "WATCH_EVENT_PAUSED",
    "WATCH_EVENT_SEEK_BACKWARD",
    "WATCH_EVENT_SEEK_FORWARD",
    "WATCH_EVENT_STARTED",
    "WATCH_TICK_TEXT",
    "chat_blocks",
    "decision_blocks",
    "earliest_time",
    "event_blocks",
    "parse_reply",
    "resolve_at",
    "slices_from_records",
    "tick_text",
    "upcoming_lines",
    "watched_lines",
]
