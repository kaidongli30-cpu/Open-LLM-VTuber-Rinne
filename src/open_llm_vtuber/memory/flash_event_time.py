"""Interpret time references as soft evidence about an already relevant event."""

from __future__ import annotations

import calendar
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable

from ..prompt_locale import EN_MEMORY_DATE_PATTERN, parse_memory_date

# Gregorian day offsets from January 1 for lunar January 1, 1901–2100.
# The values use the civil Chinese calendar (ChineseLunisolarCalendar).
_NEW_YEAR = (
    49, 38, 28, 46, 34, 24, 43, 32, 21, 40, 29, 48, 36, 25, 44, 33, 22, 41, 31, 50,
    38, 27, 46, 35, 23, 43, 32, 22, 40, 29, 47, 36, 25, 44, 34, 23, 41, 30, 49, 38,
    26, 45, 35, 24, 43, 32, 21, 40, 28, 47, 36, 26, 44, 33, 23, 42, 30, 48, 38, 27,
    45, 35, 24, 43, 32, 20, 39, 29, 47, 36, 26, 45, 33, 22, 41, 30, 48, 37, 27, 46,
    35, 24, 43, 32, 50, 39, 28, 47, 36, 26, 45, 34, 22, 40, 30, 49, 37, 27, 46, 35,
    23, 42, 31, 21, 39, 28, 48, 37, 25, 44, 33, 22, 40, 30, 49, 38, 27, 46, 35, 24,
    42, 31, 21, 40, 28, 47, 36, 25, 43, 33, 22, 41, 30, 49, 38, 27, 45, 34, 23, 42,
    31, 21, 40, 29, 47, 36, 25, 44, 32, 22, 41, 31, 49, 38, 27, 45, 34, 23, 42, 32,
    20, 39, 28, 47, 35, 25, 44, 33, 22, 41, 30, 49, 37, 26, 45, 35, 23, 42, 32, 21,
    39, 28, 47, 36, 25, 44, 33, 23, 40, 29, 48, 37, 26, 45, 35, 24, 42, 31, 20, 39,
)
_DAY = timedelta(days=1)
_YEAR = r"(?:\d{4}年|去年|前年|今年)"
_NUMBER = r"[0-9零〇一二两三四五六七八九十廿]{1,3}"
_DATE = re.compile(
    rf"(?<!\d)(?:(?P<year>{_YEAR})\s*的?\s*)?"
    rf"(?P<month>{_NUMBER})月(?:\s*(?P<day>{_NUMBER})(?:日|号)(?![码线楼房]))?"
)
_EN_DATE = re.compile(rf"(?<!\w){EN_MEMORY_DATE_PATTERN}(?!\w)")
_HOLIDAY = re.compile(rf"(?:(?P<year>{_YEAR})\s*的?\s*)?(?:春节|农历新年|大年初一)")
_RELATIVE = re.compile(r"大前天|前天|昨[天晚]|上(?:个)?(?:礼拜|星期|周)([一二三四五六日天])?|上个?月")
_YEAR_ONLY = re.compile(_YEAR)
_LAST = re.compile(r"上[次回]|上一回")
_SEMANTIC_YEAR = re.compile(rf"(?<!\d)\d{{2}}年(?={_NUMBER}月)|[零〇一二三四五六七八九]{{4}}年")
_SEMANTIC_CLOCK = re.compile(
    r"(?<![0-9])(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|"
    r"\d{1,2}[:：]\d{2}|(?:今|明|后|昨)[天早晚]|"
    r"(?:本|这|下)(?:个)?(?:周|星期)(?:[一二三四五六日天])?|[本这下](?:个)?月|周末|"
    r"(?:今|明|去|前)年|随后|到时候)"
)
_ARRIVAL = re.compile(
    r"(?:刚(?:刚)?|第一次|最初)(?:到达?|来到?|抵达|搬[到去]|移居)"
    r"(?P<place>[一-鿿]{2,16}?)(?:那会儿?|那阵子|那段时间|那天|那晚|的?时候|第一[天晚])"
)
_ARRIVAL_SOURCE = re.compile(
    r"(?:到达?|来到?|抵达|搬[到去]|移居)(?P<place>[一-鿿]{2,16}?)第一[天晚]"
)
_RECALL = re.compile(
    r"还记得|你记得|记不记得|记得吗|有没有印象|想起|忘了|还没忘|说过|"
    r"当时|上[次回]|那(?:天|晚|年|会儿?|阵子|段时间|次|一回|件|条|笔|份|把|间|家|场|套|副)|来着"
)
_FRESH = re.compile(
    r"^(?:大前天|前天|昨[天晚]|上周|上个月|[0-9一二两三四五六七八九十]+月"
    r"(?:[0-9一二两三四五六七八九十]+[号日])?)\s*[，,]?\s*"
    r"(?:我|我们)(?:刚|就|也|还|已经|才)?[^，。？!?！]{1,12}了"
)


@dataclass(frozen=True)
class TimeCue:
    text: str | None = None
    start: date | None = None
    end: date | None = None
    last_occurrence: bool = False
    reference: bool = False
    fresh_report: bool = False

    def bonus(self, day: date) -> float:
        if self.start is None or self.end is None:
            return 0.0
        distance = max((self.start - day).days, (day - self.end).days, 0)
        if distance == 0:
            return 4.0
        if distance <= 2:
            return 2.0 if distance == 1 else 1.0
        return 0.0


def _number(text: str) -> int:
    if text.isdecimal():
        return int(text)
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    text = text.replace("廿", "二十")
    if "十" in text:
        tens, units = text.split("十", 1)
        return 10 * digits[tens or "一"] + digits[units or "零"]
    return int("".join(str(digits[char]) for char in text))


def _year(text: str | None, day: date) -> int:
    if text is None or text == "今年":
        return day.year
    if text in ("去年", "前年"):
        return day.year - (1 if text == "去年" else 2)
    return int(text[:-1])


def _calendar_date(match: re.Match, day: date) -> tuple[date, date]:
    year = _year(match["year"], day)
    month = _number(match["month"])
    number = _number(match["day"]) if match["day"] else 1
    # An unlabeled month/day in a reference can cross New Year's Day.
    if match["year"] is None and (month, number) > (day.month, day.day + 2):
        year -= 1
    start = date(year, month, number)
    return start, start if match["day"] else date(year, month, calendar.monthrange(year, month)[1])


def arrival_evidence(text: str, day: date) -> Iterable[tuple[str, date]]:
    """Read an arrival milestone from a card and its immediately stated date."""
    for match in (*_ARRIVAL.finditer(text), *_ARRIVAL_SOURCE.finditer(text)):
        surrounding = text[max(0, match.start() - 18):match.end() + 12]
        dated = _DATE.search(surrounding)
        try:
            anchor = _calendar_date(dated, day)[0] if dated else day
        except (ValueError, KeyError):
            continue
        if (dated is None and match.re is _ARRIVAL) or (dated is not None and dated["day"]):
            yield match["place"], anchor


def time_cue(text: str, day: date, arrivals: dict[str, set[date]] | None = None) -> TimeCue:
    text = unicodedata.normalize("NFKC", text).strip()
    reference = bool(_RECALL.search(text))
    fresh = not reference and _FRESH.search(text) is not None and not re.search(r"[?？]", text)

    def cue(phrase: str, start: date | None = None, end: date | None = None, *, last=False):
        return TimeCue(phrase, start, end or start, last, reference, fresh)

    if arrival := _ARRIVAL.search(text):
        earlier = sorted(d for d in (arrivals or {}).get(arrival["place"], ()) if d < day)
        if earlier and (earlier[-1] - earlier[0]).days <= 14:
            return cue(arrival[0], earlier[0] - 2 * _DAY, earlier[0] + 10 * _DAY)
        return cue(arrival[0])
    if holiday := _HOLIDAY.search(text):
        year = _year(holiday["year"], day)
        for target_year in (year,) if holiday["year"] else (year, year - 1):
            if 1901 <= target_year <= 2100:
                start = date(target_year, 1, 1) + _NEW_YEAR[target_year - 1901] * _DAY
                if holiday["year"] or start <= day + 2 * _DAY:
                    return cue(holiday[0], start, start + 7 * _DAY)
        return cue(holiday[0])
    dates = sorted((*_DATE.finditer(text), *_EN_DATE.finditer(text)), key=lambda match: match.start())
    if dates:
        parsed = []
        try:
            for match in dates:
                if match.re is _DATE:
                    parsed.append(_calendar_date(match, day))
                else:
                    value = parse_memory_date(match[0], default_year=day.year)
                    if value is None:
                        return TimeCue(reference=reference, fresh_report=fresh)
                    if "," not in match[0] and value > day + 2 * _DAY:
                        value = value.replace(year=value.year - 1)
                    parsed.append((value, value))
        except (ValueError, KeyError):
            return TimeCue(reference=reference, fresh_report=fresh)
        if len(set(parsed)) == 1:
            return cue(dates[0][0], *parsed[0])
        return TimeCue(reference=reference, fresh_report=fresh)
    if relative := _RELATIVE.search(text):
        phrase = relative[0]
        if phrase.endswith("月"):
            last = day.replace(day=1) - _DAY
            return cue(phrase, last.replace(day=1), last)
        if phrase.startswith("上"):
            first = day - (day.weekday() + 7) * _DAY
            if weekday := relative[1]:
                return cue(phrase, first + "一二三四五六日".index(weekday.replace("天", "日")) * _DAY)
            return cue(phrase, first, first + 6 * _DAY)
        return cue(phrase, day - (3 if phrase == "大前天" else 2 if phrase == "前天" else 1) * _DAY)
    if year := _YEAR_ONLY.search(text):
        number = _year(year[0], day)
        if 1 <= number <= 9999:
            return cue(year[0], date(number, 1, 1), date(number, 12, 31))
    if last := _LAST.search(text):
        return cue(last[0], last=True)
    if reference:
        return cue(_RECALL.search(text)[0])
    return TimeCue(fresh_report=fresh)


def without_calendar_words(text: str) -> str:
    """Dates do not participate in the semantic comparison on either side."""
    text = unicodedata.normalize("NFKC", text)
    for pattern in (_SEMANTIC_YEAR, _HOLIDAY, _DATE, _EN_DATE, _RELATIVE, _SEMANTIC_CLOCK, _YEAR_ONLY):
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()
