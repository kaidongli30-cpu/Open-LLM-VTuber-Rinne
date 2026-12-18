"""Labels shared by the event card writer and readers."""

import re

from ..reply_language import normalize_reply_language


LABELS = {
    "type": ("记忆类型：", "Memory type: ", "記憶の種類："),
    "title": ("事件名称：", "Event name: ", "出来事名："),
    "time": ("时间：", "Time: ", "日付："),
    "scene": ("景：", "Scene: ", "情景："),
    "source": ("来源：", "Source:", "出典："),
    "diary": ("日记：", "Diary: ", "日記："),
}
_TYPES = {
    "事件": ("事件", "Event", "出来事"),
    "瞬间": ("瞬间", "Moment", "瞬間"),
}
_LANGUAGE_INDEX = {"zh": 0, "en": 1, "ja": 2}
_LEGACY_LABELS = {"type": {"ja": "記憶タイプ："}}


def card_label(field: str, language="zh") -> str:
    return LABELS[field][_LANGUAGE_INDEX[normalize_reply_language(language)]]


def card_label_prefixes(field: str, language: str | None = None) -> tuple[str, ...]:
    legacy = _LEGACY_LABELS.get(field, {})
    if language is None:
        return tuple(label.rstrip() for label in LABELS[field]) + tuple(legacy.values())
    language = normalize_reply_language(language)
    prefix = card_label(field, language).rstrip()
    return (prefix, legacy[language]) if language in legacy else (prefix,)


def card_type(value: str, language="zh") -> str:
    return _TYPES[value][_LANGUAGE_INDEX[normalize_reply_language(language)]]


def parse_card_type(value: str) -> str | None:
    return next((raw for raw, labels in _TYPES.items() if value in labels), None)


def _prefix(field: str) -> str:
    return "(?:" + "|".join(map(re.escape, card_label_prefixes(field))) + ")"


def card_field_pattern(field: str) -> re.Pattern[str]:
    return re.compile(rf"^{_prefix(field)}([^\r\n]*)", re.MULTILINE)


def card_field_value(line: str, field: str) -> str | None:
    for prefix in card_label_prefixes(field):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return None


SOURCE_LINE = re.compile(rf"^{_prefix('source')}[ \t]*\r?$", re.MULTILINE)

HEADER_LABELS = tuple(
    label for field in ("title", "time", "scene")
    for label in LABELS[field]
)
