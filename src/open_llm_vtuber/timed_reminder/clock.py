"""Find clock times and waits in a line of Chinese chat and turn them into moments.

Only today, tomorrow and the day after count. A weekday or a date is a
long-term promise, which the memory's agreement column already keeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import re

from ..memory.message_time_context import memory_day_for_timestamp

_N = r"(?:\d{1,3}|[零一二两三四五六七八九十]{1,3})"
_DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"两": 2}

_WAIT = re.compile(
    rf"(?P<half>半)\s*个?\s*(?:小时|钟头)"
    rf"|(?P<hours>{_N})\s*个?\s*(?P<and_half>半)?\s*(?:小时|钟头)(?P<hour_half>半)?"
    rf"(?:零?\s*(?P<extra>{_N})\s*分钟?)?"
    rf"|(?P<quarters>[一二两三])\s*刻钟"
    rf"|(?P<minutes>{_N})\s*(?:来|多)?\s*分钟"
)
_DAY = r"今天|今日|今晚|今早|明天|明日|明晚|明早|后天|后晚"
_PART = r"凌晨|半夜|清晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|夜晚"
_CLOCK = re.compile(
    rf"(?P<day>{_DAY})?\s*的?\s*(?P<part>{_PART})?\s*的?\s*"
    rf"(?:(?P<h24>[01]?\d|2[0-4])\s*[:：]\s*(?P<m24>[0-5]\d)(?!\d)"
    rf"|(?P<hour>(?<!\d)\d{{1,2}}|[零一二两三四五六七八九十]{{1,3}})\s*点\s*"
    rf"(?:(?P<h_half>半)|(?P<h_quarter>[一三])刻|(?P<minute>{_N})(?!\s*点)\s*分?|钟|整)?)"
)
_OTHER_DAY = re.compile(
    r"(?:(?:周|星期|礼拜)[一二三四五六日天]|[号日]|昨天|昨晚|前天|前晚|那天|当时|每天|平时)"
    r"\s*的?\s*(?:凌晨|早上|上午|中午|下午|晚上)?\s*$"
)
_PASSED_BEFORE = re.compile(r"(?:了|过了|才|刚|花|用了|已经|不到)\s*(?:快|大概|差不多|将近|整整)?\s*$")
_PASSED_AFTER = re.compile(r"\s*(?:之前|以前|前(?!后)|了|来(?!叫|喊|提醒))")
_CLOCK_PASSED = re.compile(r"\s*(?:多|过后?了|了|刚过|一点(?!刻|十))")


# “24小时不关门” is a figure of speech, and nobody sets a day-long egg timer.
_BEFORE = re.compile(r"\s*(?:钟|整)?\s*之?前(?!后)")
_EARLY = timedelta(minutes=5)  # “九点之前我叫你”
_LONGEST_WAIT = timedelta(hours=12)
# “八点叫我” before bed is the morning; a bare time further off is about another day.
_LONGEST_BARE = timedelta(hours=10, minutes=30)


@dataclass(frozen=True)
class Moment:
    phrase: str
    due: datetime
    start: int = 0
    end: int = 0


def _number(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    if "十" in text:
        tens, _, ones = text.partition("十")
        if len(tens) > 1 or len(ones) > 1:
            return None
        return _DIGITS.get(tens, 1) * 10 + _DIGITS.get(ones, 0)
    return _DIGITS[text] if len(text) == 1 else None


def _wait(match: re.Match) -> timedelta | None:
    if match["half"]:
        return timedelta(minutes=30)
    if match["hours"]:
        hours, extra = _number(match["hours"]), _number(match["extra"] or "零")
        if hours is None or extra is None:
            return None
        half = 30 if match["and_half"] or match["hour_half"] else 0
        return timedelta(hours=hours, minutes=half + extra)
    if match["quarters"]:
        return timedelta(minutes=15 * _number(match["quarters"]))
    minutes = _number(match["minutes"])
    return None if minutes is None else timedelta(minutes=minutes)


def _clock(match: re.Match, now: datetime) -> datetime | None:
    day, part = match["day"] or "", match["part"] or ""
    if match["h24"]:
        hour, minute = int(match["h24"]), int(match["m24"])
    else:
        hour = _number(match["hour"])
        minute = 30 if match["h_half"] else 0
        if match["h_quarter"]:
            minute = 15 * _number(match["h_quarter"])
        elif match["minute"]:
            minute = _number(match["minute"])
        if match["hour"] == "一" and not (
            day or part or match["h_half"] or match["h_quarter"] or match["minute"]
            or match[0].endswith(("钟", "整"))
        ):
            return None  # “快一点”, “一点都不”: a little, not one o'clock.
    if hour is None or minute is None or hour > 24 or minute > 59:
        return None
    if hour == 0:
        hour = 24  # 零点 is the coming midnight.
    if day in ("今晚", "明晚", "后晚"):
        part = part or "晚上"
    elif day in ("今早", "明早"):
        part = part or "早上"
    # Until they sleep it is still “today”: 明天 said at 1:00 is this morning on.
    start = datetime.combine(memory_day_for_timestamp(now), datetime.min.time(), now.tzinfo)
    start += timedelta(days={"明": 1, "后": 2}.get(day[:1], 0))
    if part in ("晚上", "夜里", "夜晚", "半夜", "凌晨") and (hour in (12, 24) or hour < 5):
        # The small hours belong to the night before; “明天凌晨” is the next night's end.
        small = hour % 12
        if part == "凌晨" and day[:1] in ("明", "后"):
            start -= timedelta(days=1)
        return start + timedelta(days=1, hours=small, minutes=minute)
    if part in ("下午", "傍晚", "晚上", "夜里", "夜晚") and hour < 12:
        hour += 12
    elif part == "中午" and hour < 6:
        hour += 12
    elif not part and hour <= 12 and not (match["h24"] and match["h24"].startswith("0")):
        if day[:1] in ("明", "后"):
            hour += 12 if 0 < hour < 6 else 0
        else:
            # “八点” means the next eight o'clock to come.
            for extra in (0, 12, 24, 36):
                due = start + timedelta(hours=hour % 12 + extra, minutes=minute)
                if due > now:
                    asleep = 1 <= due.hour < 6 and not 0 <= now.hour < 6
                    return None if asleep or due - now > _LONGEST_BARE else due
    return start + timedelta(hours=hour, minutes=minute)


def moments(text: str, now: datetime) -> list[Moment]:
    """Every future moment the line names, in order."""

    found, used = [], []
    for match in _WAIT.finditer(text):
        used.append(match.span())
        if _PASSED_BEFORE.search(text[: match.start()]) or _PASSED_AFTER.match(text, match.end()):
            continue
        if text.startswith(match[0], match.end()) or text[: match.start()].endswith(match[0]):
            continue  # “一个小时一个小时地”
        wait = _wait(match)
        if wait and timedelta(minutes=1) <= wait <= _LONGEST_WAIT:
            found.append((match.start(), Moment(match[0].strip(), now + wait, *match.span())))
    for match in _CLOCK.finditer(text):
        begin = match.start() + len(match[0]) - len(match[0].lstrip())
        if any(match.start() < end and start < match.end() for start, end in used):
            continue
        before = text[:begin]
        if _CLOCK_PASSED.match(text, match.end()) or _OTHER_DAY.search(before) or re.search(r"[第有这那差早晚快慢多少好]$", before):
            continue
        due = _clock(match, now)
        if due and _BEFORE.match(text, match.end()) and due - _EARLY > now:
            due -= _EARLY
        if due and timedelta(seconds=30) < due - now <= timedelta(hours=60):
            found.append((begin, Moment(match[0].strip(), due, begin, match.end())))
    return [moment for _, moment in sorted(found, key=lambda item: item[0])]
