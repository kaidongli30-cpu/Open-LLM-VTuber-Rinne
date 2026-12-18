"""Labels shared by the diary generator and its readers."""

from datetime import date
from pathlib import Path
import re

from ..prompt_locale import MEMORY_DATE_PATTERN, format_memory_date, localized_text, parse_memory_date

NEUTRAL_DIARY_PROMPTS = Path(__file__).with_name("diary_three_step_prompts") / "neutral"
_DIARY_DATE = re.compile(rf"^(?P<day>{MEMORY_DATE_PATTERN}|\d{{4}}[-./]\d{{1,2}}[-./]\d{{1,2}})")
_DIARY_TITLE_SUFFIX = re.compile(
    r"(?:[\s—–-]*(?:Rinne['’]s [Dd]iary|[凛凜]祢の日記|[凛凜]祢的日记))?"
    r"(?:\s*[（(][^\n）)]*[）)])?\s*"
)


def diary_display_day(day: str, language: str) -> str:
    if language == "zh":
        return day
    return format_memory_date(date.fromisoformat(day), language, with_year=True)


def diary_chat_heading(day: str, language: str) -> str:
    label = diary_display_day(day, language)
    return localized_text(
        language,
        f"【目标记忆日：{label}的原始聊天（按消息时间筛选；这是今天日记的主要依据）】\n",
        f"[Target memory day: {label} — original chat messages (filtered by message time; primary evidence for today's diary)]\n",
        f"【対象の記憶日：{label}の会話原文（メッセージ時刻で抽出。今日の日記の主な根拠）】\n",
    )


def diary_title_date(heading: str) -> date | None:
    """Recognize the historical Chinese/ISO date and the English/Japanese title."""
    heading = heading.strip().lstrip("\ufeff")
    match = _DIARY_DATE.match(heading)
    if match is None:
        return None
    suffix = heading[match.end():]
    if not _DIARY_TITLE_SUFFIX.fullmatch(suffix):
        return None
    value = match["day"]
    if re.fullmatch(r"\d{4}[-./]\d{1,2}[-./]\d{1,2}", value):
        try:
            return date(*map(int, re.split(r"[-./]", value)))
        except ValueError:
            return None
    return parse_memory_date(value)


def ensure_diary_title(text: str, day: str, language: str) -> str:
    if language == "zh" or not text.strip():
        return text
    label = diary_display_day(day, language)
    title = localized_text(language, label, f"{label} Rinne's diary", f"{label} 凜祢の日記")
    first, _, rest = text.strip().partition("\n")
    heading = first.rstrip().rstrip(".。!！")
    if diary_title_date(heading) is not None:
        note = re.search(r"\s*[（(][^\n）)]*[）)]\s*$", heading)
        if note:
            rest = note[0].strip() + ("\n" + rest if rest else "")
        return title + ("\n" + rest if rest else "")
    return title + "\n\n" + text
