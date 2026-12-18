"""Compact timestamp labels for chat messages shown to language models."""

from __future__ import annotations

from datetime import date, datetime, timedelta, tzinfo
import re
from typing import Any

from ..prompt_locale import MEMORY_DATE_PATTERN, format_memory_date, parse_memory_date
from ..reply_language import normalize_reply_language


MEMORY_DAY_BOUNDARY_HOUR = 3
_WEEKDAYS = {
    "zh": ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"),
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "ja": ("月曜日", "火曜日", "水曜日", "木曜日", "金曜日", "土曜日", "日曜日"),
}
_ZH_MESSAGE_TIME = re.compile(
    r"【消息时间：([^｜]+)｜记忆日：\d{4}-\d{2}-\d{2}（(\d{2}):00分界）】"
)
_LOCAL_MESSAGE_TIME = re.compile(
    rf"(?:【Message time: |【メッセージ時刻：)({MEMORY_DATE_PATTERN}) "
    r"(\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}(?::\d{2})?).*?(\d{2}):00(?: local boundary\)|区切り）)】"
)
_LOCAL_CURRENT_TIME = re.compile(
    rf"\[(?:Current time: |現在時刻：)({MEMORY_DATE_PATTERN}) (\d{{2}}:\d{{2}}).*?\]"
)
_RECENT_MEMORY_DAY = re.compile(
    rf"(?:当前记忆日：(\d{{4}}-\d{{2}}-\d{{2}})（本地03:00分界）。"
    rf"|Current memory day: ({MEMORY_DATE_PATTERN}) \(03:00 local boundary\)\."
    rf"|現在の記憶日：({MEMORY_DATE_PATTERN})（現地03:00区切り）。)"
)


def parse_message_timestamp(
    value: Any,
    *,
    local_timezone: tzinfo | None = None,
) -> datetime | None:
    """Parse one persisted timestamp and normalize it to the local timezone."""

    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    else:
        return None

    timezone_value = local_timezone or datetime.now().astimezone().tzinfo
    if timezone_value is None:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone_value)
    return parsed.astimezone(timezone_value)


def memory_day_for_timestamp(
    timestamp: datetime,
    *,
    boundary_hour: int = MEMORY_DAY_BOUNDARY_HOUR,
) -> date:
    """Return the logical day containing ``timestamp`` at a 03:00 boundary."""

    if not 0 <= boundary_hour <= 23:
        raise ValueError("boundary_hour must be between 0 and 23")
    local_timestamp = timestamp
    if local_timestamp.hour < boundary_hour:
        local_timestamp -= timedelta(days=1)
    return local_timestamp.date()


def format_message_time_label(
    timestamp: datetime | str,
    *,
    local_timezone: tzinfo | None = None,
    boundary_hour: int = MEMORY_DAY_BOUNDARY_HOUR,
    language: object = "zh",
) -> str | None:
    """Format a compact, model-facing timestamp and logical-memory-day label."""

    parsed = parse_message_timestamp(timestamp, local_timezone=local_timezone)
    if parsed is None:
        return None
    memory_day = memory_day_for_timestamp(parsed, boundary_hour=boundary_hour)
    language = normalize_reply_language(language)
    if language != "zh":
        local_day = format_memory_date(parsed.date(), language, with_year=True)
        clock = parsed.isoformat(timespec="seconds").split("T", 1)[1]
        day = format_memory_date(memory_day, language, with_year=True)
        if language == "en":
            return f"【Message time: {local_day} {clock} | Memory day: {day} ({boundary_hour:02d}:00 local boundary)】"
        return f"【メッセージ時刻：{local_day} {clock}｜記憶日：{day}（{boundary_hour:02d}:00区切り）】"
    return (
        f"【消息时间：{parsed.isoformat(timespec='seconds')}｜"
        f"记忆日：{memory_day.isoformat()}（{boundary_hour:02d}:00分界）】"
    )


def add_message_time_context(
    content: str,
    timestamp: datetime | str,
    *,
    local_timezone: tzinfo | None = None,
    boundary_hour: int = MEMORY_DAY_BOUNDARY_HOUR,
    language: object = "zh",
) -> str:
    """Prefix message text without changing the persisted original text."""

    label = format_message_time_label(
        timestamp,
        local_timezone=local_timezone,
        boundary_hour=boundary_hour,
        language=language,
    )
    if not label:
        return content
    return f"{label}\n{content}"


def is_message_time_label(line: str) -> bool:
    """Accept only a label that could have been produced by the renderer."""
    match = _ZH_MESSAGE_TIME.fullmatch(line)
    try:
        if match:
            return format_message_time_label(match[1], boundary_hour=int(match[2])) == line
        match = _LOCAL_MESSAGE_TIME.fullmatch(line)
        if not match:
            return False
        day = parse_memory_date(match[1])
        if day is None:
            return False
        timestamp = f"{day.isoformat()}T{match[2]}"
        stamp = datetime.fromisoformat(timestamp)
        language = "en" if line.startswith("【Message time: ") else "ja"
        return format_message_time_label(
            stamp, boundary_hour=int(match[3]), local_timezone=stamp.tzinfo, language=language
        ) == line
    except ValueError:
        return False


def format_current_time_context(now: datetime, language: object = "zh") -> str:
    language = normalize_reply_language(language)
    day = memory_day_for_timestamp(now)
    weekday = _WEEKDAYS[language][now.weekday()]
    if language == "zh":
        return (
            f"[当前时间：{now.strftime('%Y年%m月%d日 %H:%M')}，{weekday}；"
            f"当前记忆日：{day.isoformat()}（凌晨03:00分界）。"
            "这是当前的准确时间与记忆日，如果回复中涉及信息请务必遵守]"
        )
    clock = now.strftime("%H:%M")
    today = format_memory_date(now.date(), language, with_year=True)
    memory_day = format_memory_date(day, language, with_year=True)
    if language == "en":
        return (
            f"[Current time: {today} {clock}, {weekday}. "
            f"Current memory day: {memory_day} (03:00 local boundary). "
            "Use this exact time and memory day whenever your reply refers to them.]"
        )
    return (
        f"[現在時刻：{today} {clock}、{weekday}。現在の記憶日：{memory_day}（03:00区切り）。"
        "これが現在の正確な時刻と記憶日です。返信で触れる場合は必ずこの情報に従ってください。]"
    )


def is_localized_current_time_context(line: str) -> bool:
    match = _LOCAL_CURRENT_TIME.fullmatch(line)
    if not match:
        return False
    day = parse_memory_date(match[1])
    if day is None:
        return False
    try:
        stamp = datetime.fromisoformat(f"{day.isoformat()}T{match[2]}")
    except ValueError:
        return False
    language = "en" if line.startswith("[Current time: ") else "ja"
    return format_current_time_context(stamp, language) == line


def recent_memory_day_from_context(text: str) -> date | None:
    match = _RECENT_MEMORY_DAY.search(text)
    if not match:
        return None
    if match[1] is not None:
        try:
            return date.fromisoformat(match[1])
        except ValueError:
            return None
    return parse_memory_date(match[2] or match[3])


def format_recent_memory_day_context(day: date, language: object = "zh") -> str:
    language = normalize_reply_language(language)
    if language == "zh":
        return f"当前记忆日：{day.isoformat()}（本地03:00分界）。"
    display = format_memory_date(day, language, with_year=True)
    if language == "en":
        return f"Current memory day: {display} (03:00 local boundary)."
    return f"現在の記憶日：{display}（現地03:00区切り）。"


__all__ = [
    "MEMORY_DAY_BOUNDARY_HOUR",
    "add_message_time_context",
    "format_message_time_label",
    "memory_day_for_timestamp",
    "parse_message_timestamp",
]
