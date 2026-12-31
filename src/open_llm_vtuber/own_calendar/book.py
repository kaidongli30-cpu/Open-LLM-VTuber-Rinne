"""Her calendar itself: what is on it, how she writes to it, how she reads it.

It is hers. She adds and crosses out on one line of her private scene card,
in her own words; the program only keeps the list and shows her the days
around today. Other sources (a copied-in calendar, later) are entries like any
other, so nothing here depends on them being reachable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from loguru import logger

from ..timed_reminder.card import _days
from ..watch_together.state import write_json_atomic
from . import prompts

WEEKDAYS = "一二三四五六日"
FURTHEST = timedelta(days=400)
STALE_AFTER = timedelta(days=60)  # a weekly thing nobody mentioned for this long
FAR_SHOWN = 8
MAX_WHAT = 60


@dataclass
class Entry:
    kind: str  # "dated" or "weekly"
    what: str
    start: str | None = None  # "HH:MM"
    end: str | None = None
    day: date | None = None  # dated; weekly: not before this day (if known)
    last_day: date | None = None  # dated: several days in a row; weekly: not after
    weekday: int | None = None  # weekly: Monday is 0
    skips: list[date] = field(default_factory=list)  # weekly: not on these days
    source: str = "chat"
    made_at: datetime | None = None
    confirmed_at: datetime | None = None
    # Crossed out by her, but it came from elsewhere: kept so that copying the
    # other calendar in again does not bring it back.
    gone: bool = False
    ext_id: str = ""
    # Copied in from elsewhere: the name as it stands there. `what` is then the
    # short name she uses for it.
    full: str = ""

    def covers(self, day: date) -> bool:
        if self.gone:
            return False
        if self.kind == "weekly":
            return (
                self.weekday == day.weekday()
                and day not in self.skips
                and (self.day is None or day >= self.day)
                and (self.last_day is None or day <= self.last_day)
            )
        return self.day is not None and self.day <= day <= (self.last_day or self.day)


# -- the file --------------------------------------------------------------------


class CalendarBook:
    def __init__(self, history_root: Path) -> None:
        self.directory = Path(history_root) / "own_calendar"
        self.path = self.directory / "calendar.json"
        self.readable = self.directory / "凛祢的日历.txt"

    def load(self) -> list[Entry]:
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))["entries"]
            return [_from_row(row) for row in rows]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("[她的日历] 本子读不出来：{}", type(exc).__name__)
            return []

    def save(self, entries: list[Entry], now: datetime) -> None:
        kept = prune(entries, now.date())
        write_json_atomic(
            self.path, {"version": 1, "entries": [_to_row(entry) for entry in kept]}
        )
        try:
            self.readable.write_text(readable_text(kept, now), encoding="utf-8")
        except OSError as exc:
            logger.warning("[她的日历] 文字版没写成：{}", type(exc).__name__)


def _iso(value):
    return value.isoformat() if value is not None else None


def _to_row(entry: Entry) -> dict:
    return {
        "kind": entry.kind,
        "what": entry.what,
        "start": entry.start,
        "end": entry.end,
        "day": _iso(entry.day),
        "last_day": _iso(entry.last_day),
        "weekday": entry.weekday,
        "skips": [day.isoformat() for day in entry.skips],
        "source": entry.source,
        "made_at": _iso(entry.made_at),
        "confirmed_at": _iso(entry.confirmed_at),
        "gone": entry.gone,
        "ext_id": entry.ext_id,
        "full": entry.full,
    }


def _from_row(row: dict) -> Entry:
    def day(value):
        return date.fromisoformat(value) if value else None

    def stamp(value):
        return datetime.fromisoformat(value) if value else None

    kind = row["kind"]
    if kind not in ("dated", "weekly"):
        raise ValueError("unknown kind")
    return Entry(
        kind=kind,
        what=str(row["what"]),
        start=row.get("start"),
        end=row.get("end"),
        day=day(row.get("day")),
        last_day=day(row.get("last_day")),
        weekday=row.get("weekday"),
        skips=[date.fromisoformat(value) for value in row.get("skips", [])],
        source=row.get("source", "chat"),
        made_at=stamp(row.get("made_at")),
        confirmed_at=stamp(row.get("confirmed_at")),
        gone=bool(row.get("gone", False)),
        ext_id=row.get("ext_id", ""),
        full=row.get("full", ""),
    )


def prune(entries: list[Entry], today: date) -> list[Entry]:
    """Days gone by drop off by themselves, as they do from anyone's mind."""

    kept = []
    for entry in entries:
        if entry.kind == "dated":
            if entry.day is None or (entry.last_day or entry.day) < today - timedelta(days=1):
                continue
        else:
            if entry.last_day is not None and entry.last_day < today:
                continue  # a weekly thing whose term is over
            entry.skips = [day for day in entry.skips if day >= today]
        kept.append(entry)
    return kept


# -- what she writes -------------------------------------------------------------

_TIME = (
    r"(?P<h1>\d{1,2})\s*[:：]\s*(?P<m1>\d{2})"
    r"(?:\s*[-~～—–至到]\s*(?P<h2>\d{1,2})\s*[:：]\s*(?P<m2>\d{2}))?"
)
_NOTE = r"(?:\s*[（(][^（）()]{1,5}[）)])?"  # “（周三）” after a date
_DATED = re.compile(
    r"^(?:(?P<year>20\d\d)\s*[-/.年]\s*)?(?P<month>\d{1,2})\s*[-/.月]\s*(?P<dom>\d{1,2})\s*日?"
    + _NOTE
    + r"(?:\s*[~～—–至到]\s*(?:(?P<month2>\d{1,2})\s*[-/.月]\s*)?(?P<dom2>\d{1,2})\s*日?"
    + _NOTE
    + r")?\s*(?:"
    + _TIME
    + r")?\s*(?P<what>.*)$"
)
_WEEKLY = re.compile(
    r"^每\s*(?:(?P<all>天|日)|个?(?:周|星期|礼拜)\s*(?P<first>[一二三四五六日天])"
    r"(?P<more>(?:\s*[、,，和及/]\s*(?:周|星期|礼拜)?\s*[一二三四五六日天])*))\s*(?:"
    + _TIME
    + r")?\s*(?P<what>.*)$"
)


def _clock(match) -> tuple[str | None, str | None]:
    def one(hour, minute):
        if hour is None:
            return None
        hour, minute = int(hour), int(minute)
        if hour > 23 or minute > 59:
            raise ValueError("not a time of day")
        return f"{hour:02d}:{minute:02d}"

    return one(match["h1"], match["m1"]), one(match["h2"], match["m2"])


def _what(match) -> str:
    return match["what"].strip(" ，,。：:、")[:MAX_WHAT]


def _parse(piece: str, now: datetime) -> list[Entry]:
    today = now.date()
    match = _WEEKLY.match(piece)
    if match:
        start, end = _clock(match)
        if match["all"]:
            weekdays = list(range(7))
        else:
            letters = match["first"] + "".join(re.findall(r"[一二三四五六日天]", match["more"] or ""))
            weekdays = sorted({WEEKDAYS.index("日" if c == "天" else c) for c in letters})
        return [
            Entry("weekly", _what(match), start, end, weekday=weekday)
            for weekday in weekdays
        ]
    match = _DATED.match(piece)
    if not match:
        return []
    start, end = _clock(match)
    year = int(match["year"] or today.year)
    day = date(year, int(match["month"]), int(match["dom"]))
    if not match["year"] and (today - day).days > 30:
        day = date(year + 1, day.month, day.day)  # “01-29” written in December
    last_day = None
    if match["dom2"]:
        last_day = date(day.year, int(match["month2"] or day.month), int(match["dom2"]))
        if last_day < day:
            last_day = date(day.year + 1, last_day.month, last_day.day)
        if last_day == day:
            last_day = None
    if day - today > FURTHEST:
        return []
    return [Entry("dated", _what(match), start, end, day=day, last_day=last_day)]


def read_calendar_line(line: str | None, now: datetime) -> list[tuple[bool, Entry]] | None:
    """(crossed out?, entry) for each thing she wrote; None when unusable."""

    if line is None:
        return None
    text = line.strip()
    if not text or text.startswith(("没有", "无")):
        return []
    found = []
    for piece in re.split(r"[；;\n]+", text):
        piece = piece.strip(" ，,。")
        remove = piece.startswith("划掉")
        if remove:
            piece = piece[2:].lstrip(" ：:，,")
        try:
            entries = _parse(piece, now) if piece else []
        except ValueError:  # 02-30, 25:00
            entries = []
        found.extend((remove, entry) for entry in entries)
    return found or None  # Something is written there, but nothing to act on.


def _plain(text: str) -> str:
    return re.sub(r"[\s，,。、；;：:（）()“”\"'·~～\-]", "", text)


def same_thing(one: str, other: str) -> bool:
    one, other = _plain(one), _plain(other)
    if not one or not other:
        return True  # nothing said about what: the day and the time decide
    if one in other or other in one:
        return True
    shared = SequenceMatcher(None, one, other).find_longest_match(
        0, len(one), 0, len(other)
    ).size
    return shared >= max(2, 0.6 * min(len(one), len(other)))


def foreign(text: str) -> bool:
    """A name she would not say as it stands: Latin words or kana in it."""
    return bool(re.search(r"[A-Za-z]{3}|[\u3040-\u30ff]", text))


def _called(old: Entry, said: str) -> bool:
    """He or she may use her short name for it, or the name it has elsewhere."""
    return same_thing(old.what, said) or bool(old.full and same_thing(old.full, said))


def _matches(old: Entry, new: Entry) -> bool:
    if old.kind != new.kind:
        return False
    if old.kind == "weekly":
        if old.weekday != new.weekday:
            return False
    elif old.day != new.day:
        return False
    if old.start and new.start and old.start == new.start:
        return True
    return _called(old, new.what) and bool(_plain(old.what) and _plain(new.what))


def _add(entries: list[Entry], new: Entry, now: datetime) -> None:
    for old in entries:
        if _matches(old, new):
            if old.source != "chat":
                # Copied in from elsewhere: her note never rewrites it. The same
                # time means she only confirms it; another time means he said
                # otherwise, so the copied one is crossed out and hers is kept.
                if new.start and old.start and new.start != old.start and old.kind == "dated":
                    old.gone = True
                    break
                old.gone, old.confirmed_at = False, now
                # The name was only a made-up short one: what he calls it is better.
                # She may add a remark in brackets about the old name: not part of it.
                said = re.sub(r"\s*[（(][^（）()]*[）)]\s*$", "", new.what).strip()
                fresh_name = _plain(said) not in ("", _plain(old.what), _plain(old.full))
                if foreign(old.full) and fresh_name and not foreign(said):
                    for other in entries:
                        if other.source == old.source and other.full == old.full:
                            other.what = said
                return
            # The same thing said again: her latest words are the better ones.
            if new.start:
                old.start, old.end = new.start, new.end
            if new.what:
                old.what = new.what
            if new.kind == "dated":
                old.last_day = new.last_day or old.last_day
            old.gone, old.confirmed_at = False, now
            return
    new.made_at = new.confirmed_at = now
    entries.append(new)


def _fits(old: Entry, target: Entry, alone: bool) -> bool:
    if target.start and old.start == target.start:
        return True
    if _plain(target.what):
        return _called(old, target.what)
    return alone and not target.start  # “划掉 12-30”: only clear when one thing is there


def _cross_out(entries: list[Entry], target: Entry) -> int:
    def drop(found: list[Entry]) -> int:
        for entry in found:
            if entry.source == "chat":
                entries.remove(entry)
            else:
                entry.gone = True
        return len(found)

    if target.kind == "weekly":
        there = [e for e in entries if e.kind == "weekly" and not e.gone and e.weekday == target.weekday]
        return drop([e for e in there if _fits(e, target, len(there) == 1)])
    day = target.day
    there = [e for e in entries if e.kind == "dated" and e.covers(day)]
    found = [e for e in there if _fits(e, target, len(there) == 1)]
    if found:
        return drop(found)
    # Not a thing of that one day: a weekly thing that does not happen that day.
    there = [e for e in entries if e.kind == "weekly" and e.covers(day)]
    found = [e for e in there if _fits(e, target, len(there) == 1)]
    for entry in found:
        entry.skips.append(day)
    return len(found)


def apply_changes(
    entries: list[Entry], changes: list[tuple[bool, Entry]], now: datetime
) -> tuple[int, int]:
    """Write her changes in. Returns how many were noted and how many crossed out."""

    today, noted, crossed = now.date(), 0, 0
    for remove, entry in changes:
        if remove:
            crossed += _cross_out(entries, entry)
        elif entry.kind == "weekly" or (entry.last_day or entry.day) >= today:
            _add(entries, entry, now)
            noted += 1
    return noted, crossed


# -- what she reads --------------------------------------------------------------


def _key(entry: Entry):
    return (entry.start is not None, entry.start or "", entry.what)


def on_day(entries: list[Entry], day: date) -> list[Entry]:
    return sorted((entry for entry in entries if entry.covers(day)), key=_key)


def _clock_text(entry: Entry) -> str:
    if entry.start and entry.end:
        return f"{entry.start}-{entry.end} "
    return f"{entry.start} " if entry.start else ""


def _span(entry: Entry) -> str:
    return f"{entry.day:%m-%d}～{entry.last_day:%m-%d}"


def _item(entry: Entry, now: datetime, *, today: bool = False, brief: bool = False) -> str:
    if brief and entry.kind == "weekly":
        # Days further off: when it starts and what it is are enough.
        clock = f"{entry.start} " if entry.start else ""
        stale = entry.confirmed_at and now - entry.confirmed_at > STALE_AFTER
        return (
            f"{clock}{entry.what or '有事'}{prompts.CALENDAR_WEEKLY_MARK}"
            f"{prompts.CALENDAR_STALE_MARK if stale else ''}"
        )
    text = f"{_clock_text(entry)}{entry.what or '有事'}"
    if entry.kind == "dated" and entry.last_day:
        text += f"（{_span(entry)}）"
    if entry.kind == "weekly":
        text += prompts.CALENDAR_WEEKLY_MARK
        if entry.confirmed_at and now - entry.confirmed_at > STALE_AFTER:
            text += prompts.CALENDAR_STALE_MARK
    if entry.source == "google":
        text += prompts.CALENDAR_GOOGLE_MARK
    if today and entry.start and entry.end and entry.start <= f"{now:%H:%M}" < entry.end:
        text += prompts.CALENDAR_NOW_MARK
    return text


def _day_name(day: date) -> str:
    return f"{day:%m-%d} 星期{WEEKDAYS[day.weekday()]}"


def calendar_text(entries: list[Entry], now: datetime) -> str:
    """The few lines she sees beside the current time."""

    today = now.date()
    live = [entry for entry in prune(list(entries), today) if not entry.gone]
    if not live:
        return f"{prompts.CALENDAR_HEADER}\n{prompts.CALENDAR_EMPTY}"
    lines = [prompts.CALENDAR_HEADER, prompts.CALENDAR_NOTE]
    if any(entry.source == "google" for entry in live):
        lines.append(prompts.CALENDAR_GOOGLE_NOTE)
    seen: set[int] = set()  # several days in a row are said once

    def day_items(day: date, *, is_today: bool = False, brief: bool = False) -> list[str]:
        items = []
        for entry in on_day(live, day):
            if entry.kind == "dated" and entry.last_day:
                if id(entry) in seen:
                    continue
                seen.add(id(entry))
            items.append(_item(entry, now, today=is_today, brief=brief))
        return items

    for name, ahead in (("今天", 0), ("明天", 1)):
        day = today + timedelta(days=ahead)
        items = day_items(day, is_today=ahead == 0)
        lines.append(f"{name} {_day_name(day)}：{'；'.join(items) or prompts.CALENDAR_NOTHING}。")
    later = []
    for ahead in range(2, 9):
        day = today + timedelta(days=ahead)
        if items := day_items(day, brief=True):
            later.append(f"{_day_name(day)} {'、'.join(items)}")
    if later:
        lines.append(f"之后七天：{'；'.join(later)}。")
    edge = today + timedelta(days=8)
    far = sorted(
        (e for e in live if e.kind == "dated" and e.day > edge), key=lambda e: (e.day, _key(e))
    )
    if far:
        shown = [
            f"{_span(e) if e.last_day else format(e.day, '%m-%d')} {_clock_text(e)}{e.what or '有事'}"
            + (prompts.CALENDAR_GOOGLE_MARK if e.source == "google" else "")
            for e in far[:FAR_SHOWN]
        ]
        more = f"；还有 {len(far) - FAR_SHOWN} 件更往后的" if len(far) > FAR_SHOWN else ""
        lines.append(f"更远的：{'；'.join(shown)}{more}。")
    return "\n".join(lines)


_SOURCES = {"chat": "她听你说的", "google": "从谷歌日历抄来的"}


def readable_text(entries: list[Entry], now: datetime) -> str:
    """The same list in plain words, for him to open and look at."""

    def name(entry: Entry) -> str:
        known_as = f"（原名 {entry.full}）" if entry.full and entry.full != entry.what else ""
        return f"{entry.what or '有事'}{known_as}"

    def tail(entry: Entry) -> str:
        made = f"{entry.made_at:%m-%d} 记下，" if entry.made_at else ""
        return f"（{made}{_SOURCES.get(entry.source, entry.source)}）"

    lines = [
        "凛祢自己记的日历",
        "她听你说了以后自己记的，可能有记错的；你告诉她，她会改。这个文件每次她改日历时重写，改它没有用。",
        f"更新于 {now:%Y-%m-%d %H:%M}",
        "",
        "每周固定的",
    ]
    weekly = sorted(
        (e for e in entries if e.kind == "weekly" and not e.gone),
        key=lambda e: (e.weekday, _key(e)),
    )
    for entry in weekly:
        skips = "".join(f"，{day:%m-%d} 那次没有" for day in sorted(entry.skips)[:6])
        if entry.day and entry.day > now.date():
            skips = f"，{entry.day:%m-%d} 起" + skips
        if entry.last_day:
            skips = f"，到 {entry.last_day:%m-%d}" + skips
        lines.append(
            f"- 星期{WEEKDAYS[entry.weekday]} {_clock_text(entry)}{name(entry)}{skips}{tail(entry)}"
        )
    if not weekly:
        lines.append("- 还没有")
    lines += ["", "某一天的"]
    dated = sorted(
        (e for e in entries if e.kind == "dated" and not e.gone), key=lambda e: (e.day, _key(e))
    )
    for entry in dated:
        when = _span(entry) if entry.last_day else f"{entry.day:%m-%d}"
        lines.append(f"- {when} {_clock_text(entry)}{name(entry)}{tail(entry)}")
    if not dated:
        lines.append("- 还没有")
    gone = [e for e in entries if e.gone]
    if gone:
        lines += ["", "她划掉的（别处抄来、你说过不算数的）"]
        for entry in gone:
            when = f"星期{WEEKDAYS[entry.weekday]}" if entry.kind == "weekly" else f"{entry.day:%m-%d}"
            lines.append(f"- {when} {_clock_text(entry)}{name(entry)}")
    return "\n".join(lines) + "\n"


# -- the line on her card --------------------------------------------------------


def with_calendar_line(instruction: str, now: datetime) -> str:
    """The card instruction with one more line, for what goes into her calendar."""

    for count, more in (("中间六行，", "中间七行，"), ("中间五行，", "中间六行，")):
        if count in instruction:
            text = instruction.replace(count, more, 1)
            break
    else:
        return instruction
    if "写日期前对一下：" in instruction:  # “到点叫他” has listed the days already
        days = prompts.CARD_CALENDAR_DAYS_ABOVE
    else:
        days = prompts.CARD_CALENDAR_DAYS.format(days=_days(now))
    line = prompts.CARD_CALENDAR_LINE.format(days=days)
    # After the last labelled line, before the sentences on how to write a card.
    for marker in ("\n写完卡片另起一行", "\n写卡片时，"):
        if marker in text:
            head, tail = text.split(marker, 1)
            return f"{head}\n{line}{marker}{tail}"
    return instruction
