"""Select complete prompt assets and format dates for model-visible prose."""

from datetime import date
from functools import lru_cache
from pathlib import Path
import re

from .reply_language import normalize_reply_language


MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_MONTHS = "|".join(MONTH_NAMES)
EN_MEMORY_DATE_PATTERN = rf"(?:{_MONTHS}) [0-9]{{1,2}}(?:, [0-9]{{4}})?"
CJK_MEMORY_DATE_PATTERN = r"(?:[0-9]{4}年)?[0-9]{1,2}月[0-9]{1,2}日"
MEMORY_DATE_PATTERN = rf"(?:{CJK_MEMORY_DATE_PATTERN}|{EN_MEMORY_DATE_PATTERN})"


def localized_prompt_path(path: Path, language: object) -> Path:
    language = normalize_reply_language(language)
    if language != "zh":
        localized = path.parent / language / path.name
        if localized.is_file():
            return localized
    return path


def localized_text(language: object, zh: str, en: str, ja: str) -> str:
    return {"zh": zh, "en": en, "ja": ja}[normalize_reply_language(language)]


def conversation_prompt(name: str, language: object, original: str) -> str:
    language = normalize_reply_language(language)
    if language == "zh":
        return original
    return _read_conversation_prompt(name, language)


@lru_cache(maxsize=64)
def _read_conversation_prompt(name: str, language: str) -> str:
    root = Path(__file__).resolve().parents[2] / "prompts" / "conversation"
    return (root / language / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")


def format_memory_date(value: date, language: object, *, with_year: bool = False) -> str:
    if normalize_reply_language(language) == "en":
        text = f"{MONTH_NAMES[value.month - 1]} {value.day}"
        return f"{text}, {value.year}" if with_year else text
    prefix = f"{value.year}年" if with_year else ""
    return f"{prefix}{value.month}月{value.day}日"


def parse_memory_date(text: str, *, default_year: int | None = None) -> date | None:
    text = text.strip()
    cjk = re.fullmatch(r"(?:([0-9]{4})年)?([0-9]{1,2})月([0-9]{1,2})日", text)
    if cjk:
        year, month, day = cjk.groups()
    else:
        english = re.fullmatch(rf"({_MONTHS}) ([0-9]{{1,2}})(?:, ([0-9]{{4}}))?", text)
        if not english:
            return None
        month_name, day, year = english.groups()
        month = MONTH_NAMES.index(month_name) + 1
    if year is None and default_year is None:
        return None
    try:
        return date(int(year) if year is not None else default_year, int(month), int(day))
    except ValueError:
        return None
