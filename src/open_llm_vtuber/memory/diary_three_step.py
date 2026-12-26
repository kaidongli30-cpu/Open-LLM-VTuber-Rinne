"""Official Flash transport and resumable daily publication (MON-243)."""

from __future__ import annotations

import base64
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

from loguru import logger
import requests
from yaml import YAMLError

from ..config_manager.utils import read_yaml
from ..official_route.record_storage import process_lock, replace_text
from .diary_locale import ensure_diary_title
from .diary_sentence_edits import apply_edits, parse_edits
from .diary_three_step_inputs import (
    CHECK,
    MAX_TOKENS,
    MODEL,
    READ,
    WRITE,
    build_check_user,
    build_read_user,
    build_record,
    build_write_user,
    record_json,
    request_body,
)
from .japanese_output import (
    foreign_ideographs, introduced_characters, japanese_feedback, retained_japanese_characters,
)
from .memory_llm_fallback import deepseek_memory_settings, load_memory_model_override
from ..reply_language import reply_language_from_conf
from ..usage_functions import MEMORY, record_model_call

ENDPOINT = "https://api.deepseek.com/chat/completions"
TIMEOUT_SECONDS = 300
PIPELINE = "deepseek_three_step"
BLANK_WRITE = "blank_write"


class DiaryBusy(OSError):
    """Another process is generating this diary."""


@dataclass(frozen=True)
class BlankDiaryInput:
    """The legacy writer's messages for a day without chat."""

    system: str
    user: str

    def request_body(self) -> bytes:
        payload = {
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "thinking": {"type": "enabled"},
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": self.user},
            ],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )


def configured_three_step(conf_path: Path) -> bool:
    try:
        settings = read_yaml(str(conf_path))
    except (OSError, ValueError, YAMLError):
        # Preserve the old path for unreadable configuration.
        return False
    if not isinstance(settings, dict):
        return False
    character = settings.get("character_config")
    generation = (
        character.get("diary_generation") if isinstance(character, dict) else None
    )
    return isinstance(generation, dict) and generation.get("pipeline") == PIPELINE


def _is_official_deepseek(url: str | None) -> bool:
    try:
        endpoint = urlsplit(url or "")
    except ValueError:
        return False
    return (
        endpoint.scheme == "https"
        and endpoint.netloc == "api.deepseek.com"
        and not endpoint.query
        and not endpoint.fragment
    )


def three_step_available(conf_path: Path) -> bool:
    """Use Flash only with an official provider and no diary model override."""
    if not configured_three_step(conf_path):
        return False
    if load_memory_model_override("diary", conf_path) is not None:
        return False
    settings = deepseek_memory_settings(conf_path)
    return bool(
        settings and settings.api_key and _is_official_deepseek(settings.api_url)
    )


@dataclass(frozen=True)
class FlashReply:
    http_status: int | None = None
    finish_reason: str | None = None
    content: str | None = field(default=None, repr=False)
    has_content: bool = False
    raw: bytes = field(default=b"", repr=False)
    usage: dict | None = None
    model: str | None = None
    fingerprint: str | None = None
    error: str | None = None


class FlashDiaryClient:
    """Use only the configured DeepSeek key and a fixed official destination."""

    def __init__(self, conf_path: Path):
        self.settings = deepseek_memory_settings(conf_path)

    def send(self, session: requests.Session, body: bytes) -> FlashReply:
        settings = self.settings
        if settings is None or not settings.api_key:
            return FlashReply(error="missing_deepseek_key")
        if not _is_official_deepseek(settings.api_url):
            return FlashReply(error="not_official_deepseek")
        key = settings.api_key
        if key.encode("utf-8") in body:
            return FlashReply(error="credential_in_request")
        try:
            response = session.post(
                ENDPOINT,
                data=body,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                proxies={"https": settings.proxy_url} if settings.proxy_url else {},
                timeout=TIMEOUT_SECONDS,
                allow_redirects=False,
            )
        except requests.RequestException:
            return FlashReply(error="deepseek_connection")
        raw = response.content
        if key.encode("utf-8") in raw:
            return FlashReply(
                http_status=response.status_code, error="credential_in_response"
            )
        try:
            result = json.loads(raw)
        except (UnicodeError, ValueError):
            return FlashReply(
                http_status=response.status_code, raw=raw, error="invalid_response_json"
            )
        if not isinstance(result, dict):
            return FlashReply(
                http_status=response.status_code, raw=raw, error="invalid_response_json"
            )
        choices = result.get("choices")
        choice = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        message = choice.get("message")
        message = message if isinstance(message, dict) else {}
        content = message.get("content")
        if response.status_code == 200:
            record_model_call(
                ENDPOINT, result.get("model"), usage=result.get("usage"),
                request_chars=len(body), response_chars=len(raw), function=MEMORY,
            )
        # Also guard escaped representations of secrets in an API response.
        if any(
            key in value
            for value in (
                content,
                message.get("reasoning_content"),
                result.get("model"),
                result.get("system_fingerprint"),
            )
            if isinstance(value, str)
        ):
            return FlashReply(
                http_status=response.status_code, error="credential_in_response"
            )
        return FlashReply(
            http_status=response.status_code,
            finish_reason=choice.get("finish_reason"),
            content=content if isinstance(content, str) else None,
            has_content="content" in message
            and (content is None or isinstance(content, str)),
            raw=raw,
            usage=_usage_counts(result.get("usage")),
            model=result.get("model"),
            fingerprint=result.get("system_fingerprint"),
        )


def _usage_counts(raw):
    if not isinstance(raw, dict):
        return None
    keys = (
        "prompt_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "completion_tokens",
        "total_tokens",
    )
    usage = {key: raw[key] for key in keys if type(raw.get(key)) is int}
    details = raw.get("completion_tokens_details")
    if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
        usage["reasoning_tokens"] = details["reasoning_tokens"]
    return usage


def _write_json(path, payload):
    replace_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _evaluate(stage, reply, language="zh"):
    if reply.error:
        return None, reply.error
    if reply.http_status != 200:
        return None, f"http_{reply.http_status}"
    if reply.finish_reason != "stop":
        return (
            None,
            "truncated" if reply.finish_reason == "length" else "unexpected_finish",
        )
    if reply.has_content and reply.content in (None, ""):
        return None, "empty_content"
    if not isinstance(reply.content, str) or not reply.content.strip():
        return None, "invalid_content"
    try:
        if stage == READ:
            return build_record(json.loads(reply.content), language), None
        if stage == CHECK:
            return parse_edits(reply.content, language), None
    except (ValueError, TypeError, KeyError):
        return None, "invalid_stage_json"
    return reply.content, None


def _stage_japanese_characters(stage, value, language, allowed):
    if stage == READ or value is None:
        return ""
    texts = (edit["改成"] for edit in value) if stage == CHECK else (value,)
    return introduced_characters(language, texts, allowed=allowed)


class DayJournal:
    """Commit each attempt before starting the next stage, including failures."""

    def __init__(self, root):
        self.root = root
        self.attempt_root = root / "attempts"
        self.attempt_root.mkdir(parents=True, exist_ok=True)
        self.entries = [
            json.loads(path.read_bytes())
            for path in sorted(self.attempt_root.glob("*.json"))
        ]

    def stage(self, stage, body, send, language="zh", *, allowed=frozenset()):
        digest = sha256(body).hexdigest()
        retry_chars = ""
        usable = None
        for entry in reversed(self.entries):
            if (
                entry["step"] == stage
                and entry["request_sha256"] == digest
                and not entry["failure"]
            ):
                chars = _stage_japanese_characters(stage, entry["value"], language, allowed)
                if not chars or entry.get("japanese_remaining"):
                    return entry
                retry_chars, usable = chars, entry
                break
            if (entry["step"] == stage and entry["request_sha256"] == digest
                    and entry.get("japanese_retry")):
                retry_chars, usable = entry["japanese_retry"], entry
                break
        for number in ((2,) if usable else (1, 2)):
            sent = body
            if retry_chars:
                payload = json.loads(body)
                payload["messages"][-1]["content"] += "\n\n" + japanese_feedback(retry_chars)
                sent = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            reply = send(sent)
            value, failure = _evaluate(stage, reply, language)
            chars = _stage_japanese_characters(stage, value, language, allowed)
            if failure and usable is not None:
                # Keep a structurally valid result if its language repair failed.
                value, failure = usable["value"], None
                chars = _stage_japanese_characters(stage, value, language, allowed)
            entry = {
                "step": stage,
                "request_sha256": digest,
                "attempt": number,
                "http_status": reply.http_status,
                "finish_reason": reply.finish_reason,
                "failure": failure,
                "usage": reply.usage,
                "model": reply.model,
                "system_fingerprint": reply.fingerprint,
                "value": value,
                "raw_base64": base64.b64encode(reply.raw).decode("ascii"),
            }
            if chars:
                if number == 1:
                    entry["failure"] = "japanese_characters"
                    entry["japanese_retry"] = chars
                    retry_chars, usable = chars, entry
                else:
                    entry["japanese_remaining"] = chars
                    retained_japanese_characters(f"diary/{stage}", chars)
            _write_json(
                self.attempt_root / f"{len(self.entries) + 1:06d}-{stage}.json", entry
            )
            self.entries.append(entry)
            self.write_usage()
            if entry["failure"] not in ("empty_content", "japanese_characters"):
                return entry
        return entry

    def write_usage(self):
        _write_json(
            self.root / "usage.json",
            [
                {
                    key: value
                    for key, value in entry.items()
                    if key not in ("value", "raw_base64")
                }
                for entry in self.entries
            ],
        )


def _publish_day(day, diary_path, root, source, send, language="zh"):
    journal = DayJournal(root)
    # Freeze the exact input while resuming this day's persisted steps.
    suffix = "" if language == "zh" else f".{language}"
    blank_request = root / f"blank_request{suffix}.json"
    if blank_request.is_file():
        return _publish_blank_day(
            day, diary_path, journal, blank_request.read_bytes(), send, language
        )
    material_file = root / f"read_material{suffix}.txt"
    if material_file.exists():
        material = material_file.read_bytes().decode("utf-8")
    else:
        source_input = source()
        if isinstance(source_input, BlankDiaryInput):
            body = source_input.request_body()
            replace_text(blank_request, body.decode("utf-8"))
            return _publish_blank_day(day, diary_path, journal, body, send, language)
        material = build_read_user(day, source_input, language)
        replace_text(material_file, material)
    read = journal.stage(READ, request_body(READ, material, language), send, language)
    if read["failure"]:
        _write_json(
            root / "status.json", {"failed_step": READ, "reason": read["failure"]}
        )
        logger.warning(
            "[日记] {} 材料核读失败（{}），等待下次补写。", day, read["failure"]
        )
        return False
    record = read["value"]
    replace_text(
        root / "read_response.json",
        base64.b64decode(read["raw_base64"]).decode("utf-8"),
    )
    replace_text(root / "sentence_record.json", record_json(record))

    user = build_write_user(day, material, record, language)
    allowed = foreign_ideographs(material) if language == "ja" else frozenset()
    write = journal.stage(WRITE, request_body(WRITE, user, language), send, language, allowed=allowed)
    if write["failure"]:
        _write_json(
            root / "status.json", {"failed_step": WRITE, "reason": write["failure"]}
        )
        logger.warning(
            "[日记] {} 初稿生成失败（{}），等待下次补写。", day, write["failure"]
        )
        return False
    draft = write["value"]
    replace_text(root / "draft.txt", draft)

    check = journal.stage(
        CHECK, request_body(CHECK, build_check_user(day, user, draft, language), language), send, language, allowed=allowed
    )
    if check["failure"]:
        final = draft
        review = {"status": "unchecked", "reason": check["failure"], "edits": []}
        logger.warning(
            "[日记] {} 检查失败（{}），未检查的初稿仍等待批准。", day, check["failure"]
        )
    else:
        final, edits = apply_edits(draft, check["value"])
        review = {"status": "checked", "edits": edits}
        if not final.strip():
            final = draft
            review["status"] = "unchecked"
            review["reason"] = "empty_after_edits"
            logger.warning("[日记] {} 检查后的稿件为空，原初稿仍等待批准。", day)
    _write_json(
        root / "check_response.json",
        None if check["failure"] else {"问题": check["value"]},
    )
    _write_json(root / "edit_log.json", review)
    final = ensure_diary_title(final, day, language)
    return _publish_final(diary_path, root, final, {"check": review["status"]})


def _publish_blank_day(day, diary_path, journal, body, send, language="zh"):
    root = journal.root
    write = journal.stage(BLANK_WRITE, body, send, language)
    if write["failure"]:
        _write_json(
            root / "status.json",
            {"blank_day": True, "failed_step": BLANK_WRITE, "reason": write["failure"]},
        )
        logger.warning(
            "[日记] {} 空白日写稿失败（{}），当天未出稿。", day, write["failure"]
        )
        return False

    draft = write["value"]
    replace_text(root / "draft.txt", draft)
    _write_json(
        root / "edit_log.json",
        {"status": "not_applicable", "reason": "blank_day", "edits": []},
    )
    final = ensure_diary_title(draft, day, language)
    return _publish_final(
        diary_path, root, final, {"blank_day": True, "check": "not_applicable"}
    )


def _publish_final(diary_path, root, final, status):
    replace_text(root / "final.txt", final)
    _write_json(
        root / "status.json",
        {"status": "ready_for_approval", **status},
    )
    # Recheck after model I/O to preserve a diary saved in the meantime.
    if not diary_path.is_file() or not diary_path.stat().st_size:
        replace_text(diary_path, final)
    return True


def generate_three_step(
    day: str,
    diary_path: Path,
    conf_path: Path,
    source: Callable[[], str | BlankDiaryInput],
    *,
    send: Callable[[bytes], FlashReply] | None = None,
) -> bool:
    root = diary_path.parent / ".generation" / day / "three_step"
    try:
        with process_lock(root / ".diary.lock", timeout=0, timeout_error=DiaryBusy()):
            if diary_path.is_file() and diary_path.stat().st_size:
                return False
            with ExitStack() as stack:
                if send is None:
                    session = stack.enter_context(requests.Session())
                    session.trust_env = False
                    session.mount(
                        "https://", requests.adapters.HTTPAdapter(max_retries=0)
                    )
                    client = FlashDiaryClient(conf_path)

                    def send(body):
                        return client.send(session, body)

                return _publish_day(
                    day,
                    diary_path,
                    root,
                    source,
                    send,
                    reply_language_from_conf(conf_path),
                )
    except DiaryBusy:
        logger.info("[日记] {} 已有生成进程，跳过本次请求。", day)
        return False
