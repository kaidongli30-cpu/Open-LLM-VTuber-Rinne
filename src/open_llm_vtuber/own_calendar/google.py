"""Copies his Google calendar into her own book, now and then.

Only one of several ways things get into her calendar. The link is a secret
kept in a file beside the book and is never logged. When it cannot be read,
nothing changes: what she has stays as it is.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
import threading
import urllib.request

from loguru import logger

from ..watch_together.state import write_json_atomic
from . import prompts
from .book import MAX_WHAT, CalendarBook, Entry, foreign

SOURCE = "google"
LINK_FILE = "谷歌日历链接.txt"
STATE_FILE = "google_sync.json"
EVERY = timedelta(hours=3)
RETRY_AFTER = timedelta(minutes=20)
AHEAD = timedelta(days=180)
MAX_BYTES = 5_000_000
_WEEKDAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
# Used only when this Python has no time zone data (Windows without tzdata).
_FIXED_OFFSETS = {"Asia/Tokyo": 9, "Asia/Seoul": 9, "Asia/Shanghai": 8, "Asia/Hong_Kong": 8,
                  "Asia/Taipei": 8, "Asia/Singapore": 8, "UTC": 0, "Etc/UTC": 0}


# -- reading the file --------------------------------------------------------------


def _unescape(text: str) -> str:
    return re.sub(r"\\([nN,;\\])", lambda m: " " if m[1] in "nN" else m[1], text).strip()


def _events(text: str) -> list[dict]:
    """Each VEVENT as {NAME: [(params, value), …]}; alarms inside are left out."""

    lines = re.sub(r"\r?\n[ \t]", "", text).splitlines()
    events, current, depth = [], None, 0
    for line in lines:
        if line == "BEGIN:VEVENT":
            current, depth = {}, 0
        elif current is None:
            continue
        elif line.startswith("BEGIN:"):
            depth += 1
        elif line == "END:VEVENT":
            events.append(current)
            current = None
        elif line.startswith("END:"):
            depth -= 1
        elif depth == 0 and ":" in line:
            head, value = line.split(":", 1)
            name, *params = head.split(";")
            current.setdefault(name.upper(), []).append(
                (dict(p.split("=", 1) for p in params if "=" in p), value)
            )
    return events


def _zone(name: str | None):
    if not name:
        return None
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:  # noqa: BLE001 - no tz data, or a name it does not know
        hours = _FIXED_OFFSETS.get(name)
        return timezone(timedelta(hours=hours)) if hours is not None else None


def _when(params: dict, value: str) -> tuple[date, datetime | None]:
    """(local day, local time or None for a whole day)."""

    value = value.strip()
    if params.get("VALUE") == "DATE" or len(value) == 8:
        return datetime.strptime(value[:8], "%Y%m%d").date(), None
    moment = datetime.strptime(value[:15], "%Y%m%dT%H%M%S")
    if value.endswith("Z"):
        moment = moment.replace(tzinfo=timezone.utc).astimezone()
    else:
        zone = _zone(params.get("TZID"))
        # No zone we can tell: taken as this computer's own time.
        moment = moment.replace(tzinfo=zone).astimezone() if zone else moment.astimezone()
    return moment.date(), moment


def _one(event: dict, name: str):
    found = event.get(name)
    return found[0] if found else None


def _clock(start: datetime | None, end: datetime | None) -> tuple[str | None, str | None]:
    if start is None:
        return None, None
    same_day = end is not None and end.date() == start.date() and end > start
    return f"{start:%H:%M}", f"{end:%H:%M}" if same_day else None


def _steps(rule: dict, first: date, until: date):
    """Days a repeating event falls on, for the kinds not kept as “every week”."""

    freq, interval = rule.get("FREQ"), max(1, int(rule.get("INTERVAL", 1)))
    count = int(rule["COUNT"]) if rule.get("COUNT", "").isdigit() else None
    day, made = first, 0
    while day <= until and made < 2000 and (count is None or made < count):
        yield day
        made += 1
        if freq == "DAILY":
            day += timedelta(days=interval)
        elif freq == "WEEKLY":
            day += timedelta(weeks=interval)
        elif freq in ("MONTHLY", "YEARLY"):
            months = interval * (12 if freq == "YEARLY" else 1)
            for _ in range(48):  # skip months without that day
                total = day.year * 12 + day.month - 1 + months
                try:
                    day = date(total // 12, total % 12 + 1, first.day)
                    break
                except ValueError:
                    day = date(total // 12, total % 12 + 1, 1)
            else:
                return
        else:
            return


def entries_from_ics(text: str, now: datetime) -> list[Entry]:
    """What his calendar holds from yesterday on, as entries for her book."""

    today = now.date()
    horizon = today + AHEAD
    events = _events(text)
    moved: dict[str, set[date]] = {}  # one occurrence changed or dropped
    for event in events:
        if (rid := _one(event, "RECURRENCE-ID")) and (uid := _one(event, "UID")):
            moved.setdefault(uid[1], set()).add(_when(*rid)[0])
    found: list[Entry] = []

    def add(kind, ext_id, what, start, end, **more):
        found.append(Entry(kind, what, start, end, source=SOURCE, ext_id=ext_id,
                           made_at=now, confirmed_at=now, full=what, **more))

    for event in events:
        try:
            uid, begin = _one(event, "UID"), _one(event, "DTSTART")
            if not uid or not begin:
                continue
            status = _one(event, "STATUS")
            if status and status[1].upper() == "CANCELLED":
                continue
            what = _unescape((_one(event, "SUMMARY") or ({}, ""))[1])[:MAX_WHAT] or "有事"
            day, start_at = _when(*begin)
            finish = _one(event, "DTEND")
            end_day, end_at = _when(*finish) if finish else (day, None)
            start, end = _clock(start_at, end_at)
            last_day = None
            if start_at is None and end_day > day + timedelta(days=1):
                last_day = end_day - timedelta(days=1)  # whole days: the end is exclusive
            elif start_at is not None and end_at is not None and end_day > day:
                # Past midnight: a flight, a night out. Kept on the day it starts.
                last_day = end_day if end_day > day + timedelta(days=1) else None
            rid = _one(event, "RECURRENCE-ID")
            raw_rule = _one(event, "RRULE")
            if rid or not raw_rule:
                if (last_day or day) >= today - timedelta(days=1) and day <= horizon:
                    suffix = f"#{_when(*rid)[0]:%Y%m%d}" if rid else ""
                    add("dated", uid[1] + suffix, what, start, end, day=day, last_day=last_day)
                continue
            rule = dict(part.split("=", 1) for part in raw_rule[1].split(";") if "=" in part)
            skips = set(moved.get(uid[1], ()))
            for params, value in event.get("EXDATE", ()):
                for piece in value.split(","):
                    skips.add(_when(params, piece)[0])
            until = _when({}, rule["UNTIL"])[0] if rule.get("UNTIL") else None
            names = [d[-2:] for d in rule.get("BYDAY", "").split(",") if d[-2:] in _WEEKDAYS]
            plain_weekly = (
                rule.get("FREQ") == "WEEKLY"
                and int(rule.get("INTERVAL", 1)) == 1
                and all(len(d) == 2 for d in rule.get("BYDAY", "").split(",") if d)
            )
            if plain_weekly:
                if rule.get("COUNT", "").isdigit():
                    per_week = max(1, len(names))
                    until = day + timedelta(weeks=-(-int(rule["COUNT"]) // per_week))
                if until is not None and until < today:
                    continue
                for name in names or [_WEEKDAYS[day.weekday()]]:
                    weekday = _WEEKDAYS.index(name)
                    add("weekly", f"{uid[1]}@{name}", what, start, end, weekday=weekday,
                        day=day if day > today else None, last_day=until,
                        skips=sorted(d for d in skips if d >= today and d.weekday() == weekday))
                continue
            stop = min(until, horizon) if until else horizon
            for when in _steps(rule, day, stop):
                if when >= today - timedelta(days=1) and when not in skips:
                    add("dated", f"{uid[1]}#{when:%Y%m%d}", what, start, end, day=when)
        except (ValueError, KeyError, TypeError, OverflowError):
            continue  # one odd event never spoils the rest
    return found


# -- writing it into her book --------------------------------------------------------


def _shape(entry: Entry):
    return (entry.kind, entry.day if entry.kind == "dated" else entry.weekday,
            entry.start, entry.end)


def short_names(entries: list[Entry]) -> dict[str, str]:
    """The names she already uses for what was copied in, by the name it has there."""
    return {
        entry.full: entry.what
        for entry in entries
        if entry.source == SOURCE and entry.full and entry.what != entry.full
    }


def _short(answer: str | None) -> str | None:
    """The model's answer if it can serve as a name, else None."""
    text = (answer or "").strip().splitlines()[0].strip(" 　“”\"'‘’「」。，,.：:") if answer else ""
    if not 1 <= len(text) <= 10 or foreign(text) or not re.search(r"[\u4e00-\u9fff]", text):
        return None
    return text


def name_new(fresh: list[Entry], known: dict[str, str], skip: list[str], ask) -> dict[str, str]:
    """Short names for foreign names she has none for yet. `skip` (names the model
    gave nothing usable for) is added to in place, so they are not asked again."""

    found: dict[str, str] = {}
    taken = set(known.values())
    for title in dict.fromkeys(entry.full for entry in fresh):
        if not title or title in known or title in skip or not foreign(title):
            continue
        answer = ask(prompts.SHORT_NAME_PROMPT.replace("{name}", title))
        if answer is None:
            break  # the local model cannot be asked now: next copy
        short = _short(answer)
        if short is None or short in taken:
            skip.append(title)
            continue
        found[title] = short
        taken.add(short)
    return found


def merge(
    entries: list[Entry], fresh: list[Entry], names: dict[str, str] | None = None
) -> list[Entry]:
    """Her book with the copied part replaced; what she heard from him is untouched."""

    old = {entry.ext_id: entry for entry in entries if entry.source == SOURCE}
    merged = [entry for entry in entries if entry.source != SOURCE]
    called = {**(names or {}), **short_names(entries)}  # a name in use is kept
    for entry in fresh:
        entry.what = called.get(entry.full, entry.what)
        before = old.get(entry.ext_id)
        if before is not None:
            entry.made_at = before.made_at or entry.made_at
            # He told her it was off: stays crossed out until the event itself changes.
            entry.gone = before.gone and _shape(before) == _shape(entry)
            if entry.kind == "weekly":
                entry.skips = sorted(set(entry.skips) | set(before.skips))
        merged.append(entry)
    return merged


def _read_link(directory: Path) -> str | None:
    try:
        for line in (directory / LINK_FILE).read_text(encoding="utf-8-sig").split():
            if line.startswith("https://") and line.endswith(".ics"):
                return line
    except (OSError, UnicodeError):
        pass
    return None


def fetch(link: str) -> str:
    request = urllib.request.Request(link, headers={"User-Agent": "calendar-reader"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - https only
        return response.read(MAX_BYTES).decode("utf-8", "replace")


def _state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _stamp(state: dict, key: str) -> datetime | None:
    try:
        return datetime.fromisoformat(state[key])
    except (KeyError, ValueError, TypeError):
        return None


def due(book: CalendarBook, now: datetime) -> bool:
    if _read_link(book.directory) is None:
        return False
    state = _state(book.directory / STATE_FILE)
    tried, done = _stamp(state, "tried_at"), _stamp(state, "copied_at")
    if tried is not None and timedelta(0) <= now - tried < RETRY_AFTER:
        return False  # this process or the other one has just tried
    return done is None or not timedelta(0) <= now - done < EVERY


def copy_in(book: CalendarBook, now: datetime, *, read=fetch, ask=None) -> int | None:
    """Copy once. Returns how many entries came from Google, or None when it failed.

    `ask` puts a prompt to the small local model and returns its words (None when
    it cannot be asked); with it, foreign names get a short name she can say."""

    link = _read_link(book.directory)
    if link is None:
        return None
    path = book.directory / STATE_FILE
    state = _state(path)
    state["tried_at"] = now.isoformat()
    write_json_atomic(path, state)
    try:
        fresh = entries_from_ics(read(link), now)
    except Exception as exc:  # noqa: BLE001 - offline, link reset, anything: keep what she has
        state["last_error"] = type(exc).__name__
        write_json_atomic(path, state)
        logger.warning("[她的日历] 谷歌日历这次没抄到（{}），本子照旧", type(exc).__name__)
        return None
    names: dict[str, str] = {}
    if ask is not None:
        try:
            # Asking takes seconds, so it is done before her book is read for
            # the merge: nothing she notes meanwhile is written over.
            skip = [str(name) for name in state.get("unnamed", [])][-200:]
            names = name_new(fresh, short_names(book.load()), skip, ask)
            state["unnamed"] = skip
        except Exception as exc:  # noqa: BLE001 - names are a nicety
            logger.warning("[她的日历] 这次没起成简称：{}", type(exc).__name__)
    book.save(merge(book.load(), fresh, names), now)
    state.update(copied_at=now.isoformat(), count=len(fresh), last_error=None)
    write_json_atomic(path, state)
    logger.info("[她的日历] 从谷歌日历抄了 {} 件", len(fresh))
    return len(fresh)


_running = threading.Lock()


def local_model(conf_path: Path):
    """How to ask the small local model for a few words; None when it is not set up."""
    try:
        from ..timed_reminder.judge import AgreementJudge

        judge = AgreementJudge.from_config(conf_path)
    except Exception:  # noqa: BLE001 - no such model here: names stay as they are
        return None
    return lambda prompt: judge.answer(prompt, 24)


def copy_in_background(
    book: CalendarBook, now: datetime, conf_path: Path | None = None, *, wait: float = 0
) -> bool:
    """Start a copy if it is time. The turn in progress waits for it at most
    `wait` seconds: after a night apart she should not read yesterday's copy."""

    if not due(book, now) or not _running.acquire(blocking=False):
        return False

    def work():
        try:
            copy_in(book, now, ask=local_model(conf_path) if conf_path else None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[她的日历] 抄谷歌日历出错：{}", type(exc).__name__)
        finally:
            _running.release()

    thread = threading.Thread(target=work, name="own-calendar-google", daemon=True)
    thread.start()
    if wait > 0:
        thread.join(wait)
    return True
