"""Flag non-CP932 ideographs introduced in Japanese model prose."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
from pathlib import Path
import re

from loguru import logger

from .diary_sources import history_files
from .message_time_context import memory_day_for_timestamp, parse_message_timestamp

_IDEOGRAPH = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_SOURCE_CHARS = ContextVar("ja_chat_source_chars", default=frozenset())


@lru_cache(maxsize=8192)
def _cp932_missing(char):
    try:
        char.encode("cp932")
    except UnicodeEncodeError:
        return True
    return False


def foreign_ideographs(text):
    return frozenset(char for char in _IDEOGRAPH.findall(text) if _cp932_missing(char))


def source_characters(history, days, language):
    if language != "ja" or history is None:
        return frozenset()
    days = {str(day) for day in days}
    if not days:
        return frozenset()
    result = set()
    for source in history_files(Path(history)):
        try:
            rows = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("role") not in {"human", "ai", "user", "assistant"}:
                continue
            content = row.get("content")
            if not isinstance(content, str):
                continue
            stamp = parse_message_timestamp(row.get("timestamp"))
            if stamp is not None and str(memory_day_for_timestamp(stamp)) in days:
                result.update(foreign_ideographs(content))
    return frozenset(result)


@contextmanager
def background_source(allowed):
    token = _SOURCE_CHARS.set(allowed)
    try:
        yield
    finally:
        _SOURCE_CHARS.reset(token)


def introduced_characters(language, texts, *, allowed=None):
    if language != "ja":
        return ""
    chars = foreign_ideographs("\n".join(texts))
    return "".join(sorted(chars - (_SOURCE_CHARS.get() if allowed is None else allowed)))


def japanese_feedback(chars):
    letters = "、".join(chars)
    return f"日本語として扱えない漢字（{letters}）があります。同日の原文引用は保ち、それ以外は日本語の字体や言い方に直してください。"


def retained_japanese_characters(stage, chars):
    if chars:
        logger.warning("japanese_characters_retained stage={} chars={}", stage, chars)


def event_characters(language, item):
    fields = (value for key, value in item.items() if key != "type")
    return introduced_characters(language, (
        text for value in fields
        for text in (value if isinstance(value, list) else (value,))
        if isinstance(text, str)
    ))
