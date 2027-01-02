"""His usual day, as she has gathered it from what he says.

Once a day the cheap online model reads what he said the day before and marks
the lines where he is, right then, going to bed, eating, washing or coming
back. The times are the messages' own. What counts as usual is decided
here by counting days, never by the model: a thing seen on a few days is not
a habit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
import threading
import urllib.parse
import urllib.request

from loguru import logger

from ..watch_together.state import write_json_atomic
from . import prompts

DAY_STARTS = 5  # his day runs from 05:00 to 05:00, so a late night stays one night
WINDOW = 14  # days looked back over
KEPT = 45  # days of marks kept on file
MIN_DAYS = 4  # seen on fewer days than this, it is not said to be usual
LOOSE = 180  # minutes: wider than this between the quartiles, no usual time is claimed
RETRY = timedelta(hours=1)
MAX_TEXT = 120
MAX_LINES = 400
BEDTIME_FROM = 15 * 60  # 20:00 as minutes past 05:00: an afternoon nap is not his bedtime
MOSTLY = 0.75  # this share of the days in one part of the day, and that part is named
KINDS = ("早饭", "午饭", "晚饭", "夜宵", "洗澡", "睡觉", "回来")
_DOING = {
    "早饭": "吃早饭",
    "午饭": "吃午饭",
    "晚饭": "吃晚饭",
    "夜宵": "吃夜宵",
    "洗澡": "洗澡",
    "睡觉": "睡觉",
    "回来": "回来",
}
_NOW_KINDS = ("早饭", "午饭", "晚饭", "洗澡", "睡觉")  # things he would be doing, not passing moments


class RoutineNotes:
    def __init__(self, history_root: Path) -> None:
        self.root = Path(history_root)
        self.path = self.root / "own_calendar" / "routine.json"
        self.readable = self.root / "own_calendar" / "他平常的作息.txt"

    def load(self) -> dict:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(state, dict) and isinstance(state.get("days"), dict):
                return state
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            logger.warning("[他的作息] 摘记读不出来：{}", type(exc).__name__)
        return {"version": 1, "days": {}}

    def save(self, state: dict, now: datetime) -> None:
        write_json_atomic(self.path, state)
        try:
            self.readable.write_text(readable_text(state, now), encoding="utf-8")
        except OSError as exc:
            logger.warning("[他的作息] 文字版没写成：{}", type(exc).__name__)


def his_day(moment: datetime) -> date:
    return (moment - timedelta(hours=DAY_STARTS)).date()


def _offset(clock: str) -> int:
    """Minutes past 05:00 for "HH:MM"."""

    hour, minute = clock.split(":")
    return ((int(hour) - DAY_STARTS) % 24) * 60 + int(minute)


# -- what he said ------------------------------------------------------------------


def said(root: Path, first: date, last: date) -> dict[date, list[tuple[datetime, str]]]:
    """His own messages, by his day, oldest first."""

    from ..memory.message_time_context import parse_message_timestamp

    zone = datetime.now().astimezone().tzinfo
    found: dict[date, set[tuple[datetime, str]]] = {}
    for path in list(root.glob("past_history/*.json")) + list(root.glob("*.json")):
        try:
            started = date.fromisoformat(path.name[:10])
        except ValueError:
            started = None
        if started and not first - timedelta(days=2) <= started <= last + timedelta(days=1):
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("role") != "human":
                continue
            text = row.get("content")
            stamp = parse_message_timestamp(row.get("timestamp"), local_timezone=zone)
            if not isinstance(text, str) or not text.strip() or stamp is None:
                continue
            day = his_day(stamp)
            if first <= day <= last:
                found.setdefault(day, set()).add((stamp, text))
    return {day: sorted(rows) for day, rows in found.items()}


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()[:MAX_TEXT]


_MARK = re.compile(r"^\D{0,2}(\d{1,3})\s*[｜|:：,，、.\s]\s*(" + "|".join(KINDS) + r")\W*$")


def mark_day(messages: list[tuple[datetime, str]], ask) -> dict[str, list[str]]:
    """{"晚饭": ["18:05"], ...}: the times are the messages' own."""

    messages = messages[-MAX_LINES:]
    lines = "\n".join(
        f"{number}｜{stamp:%H:%M}｜{_one_line(text)}"
        for number, (stamp, text) in enumerate(messages, 1)
    )
    answer = str(ask(prompts.ROUTINE_MARK_PROMPT.format(lines=lines)) or "").strip()
    seen: dict[str, list[str]] = {}
    read = 0
    for line in answer.splitlines():
        match = _MARK.match(line.strip())
        if not match or not 1 <= int(match[1]) <= len(messages):
            continue
        read += 1
        clock = format(messages[int(match[1]) - 1][0], "%H:%M")
        if clock not in seen.setdefault(match[2], []):
            seen[match[2]].append(clock)
    if not read and not answer.startswith(("没有", "无")):
        raise ValueError("answer not understood")
    return seen


# -- what is usual -----------------------------------------------------------------


@dataclass(frozen=True)
class Usual:
    kind: str
    first: int | None  # minutes past 05:00; None when there is no usual time
    last: int | None
    days: int
    part: str | None = None  # "晚上": the times are spread out, but within this part of the day
    late: int | None = None  # later than this is later than he usually is


def _half_hour(minutes: int) -> int:
    return int(round(minutes / 30)) * 30


def usual(state: dict, today: date) -> list[Usual]:
    """What he did on enough of the last days to call it his habit."""

    found = []
    for kind in KINDS:
        picks = []
        for back in range(1, WINDOW + 1):
            row = state["days"].get((today - timedelta(days=back)).isoformat()) or {}
            try:
                times = sorted(_offset(clock) for clock in (row.get("seen") or {}).get(kind, []))
            except (ValueError, AttributeError, TypeError):
                continue
            if kind == "睡觉":
                times = [minutes for minutes in times if minutes >= BEDTIME_FROM]
            if times:
                # Several good-nights in one night: the last one is when he slept.
                picks.append(times[-1] if kind == "睡觉" else times[0])
        if len(picks) < MIN_DAYS:
            continue
        picks.sort()

        def at(share: float) -> int:
            return picks[int(share * (len(picks) - 1) + 0.5)]

        if at(0.75) - at(0.25) > LOOSE:
            found.append(Usual(kind, None, None, len(picks), _part(picks)))
            continue
        # "Usually" is the middle third: a few early nights on a trip do not
        # make half past midnight his bedtime. Past the upper quartile is late.
        first, last = _half_hour(at(1 / 3)), _half_hour(at(2 / 3))
        found.append(Usual(kind, first, last, len(picks), late=max(last, _half_hour(at(0.75)))))
    return found


_PART_ENDS = (7 * 60, 13 * 60, 19 * 60, 24 * 60)  # 12:00, 18:00, 24:00, 05:00


def _part(picks: list[int]) -> str | None:
    """The part of the day most of them fall in, when most of them do."""

    counts = [0] * len(_PART_ENDS)
    for minutes in picks:
        counts[next(i for i, end in enumerate(_PART_ENDS) if minutes < end)] += 1
    most = max(counts)
    return prompts.ROUTINE_PARTS[counts.index(most)] if most >= MOSTLY * len(picks) else None


_PERIODS = ((5, "凌晨"), (8, "早上"), (11, "上午"), (13, "中午"), (17, "下午"), (19, "傍晚"), (24, "晚上"))


def _clock_words(offset: int) -> tuple[str, str]:
    hour, minute = divmod((offset + DAY_STARTS * 60) % 1440, 60)
    half = "半" if minute else ""
    if hour == 0:
        return "", f"零点{half}"
    period = next(name for edge, name in _PERIODS if hour < edge)
    return period, f"{hour - 12 if hour > 12 else hour}点{half}"


def _when(item: Usual) -> str:
    period, first = _clock_words(item.first)
    if item.first == item.last:
        return prompts.ROUTINE_AROUND.format(time=period + first)
    other, last = _clock_words(item.last)
    return prompts.ROUTINE_SPAN.format(
        first=period + first, last=last if other == period else other + last
    )


def _lines(items: list[Usual]) -> str:
    parts = []
    for item in items:
        what = _DOING[item.kind]
        if item.first is not None:
            parts.append(prompts.ROUTINE_USUAL.format(what=what, when=_when(item)))
        elif item.part:
            parts.append(prompts.ROUTINE_USUAL.format(what=what, when=item.part))
        else:
            parts.append(prompts.ROUTINE_LOOSE.format(what=what))
    return "；".join(parts) + "。"


def routine_text(state: dict, now: datetime) -> str | None:
    """The few lines she sees under her calendar; None while nothing is usual yet."""

    items = usual(state, his_day(now))
    if not items:
        return None
    lines = [prompts.ROUTINE_HEADER, prompts.ROUTINE_NOTE, _lines(items)]
    at = _offset(format(now, "%H:%M"))
    right_now = []
    for item in items:
        if item.first is None or item.kind not in _NOW_KINDS:
            continue
        if item.first <= at <= item.last + 15:  # not before: early for him is not his hour
            right_now.append(prompts.ROUTINE_NOW_IS.format(what=_DOING[item.kind]))
        elif item.kind == "睡觉" and at > item.late:
            right_now.append(prompts.ROUTINE_NOW_PAST)
    if right_now:
        lines.append(prompts.ROUTINE_NOW.format(what="，".join(right_now)))
    return "\n".join(lines)


def readable_text(state: dict, now: datetime) -> str:
    """The same in plain words, with each day's marks, for him to open and look at."""

    today = his_day(now)
    items = usual(state, today)
    lines = ["她心里的“你平常的作息”（每天更新一次，看的是最近两周你说的话）", ""]
    lines.append(_lines(items) if items else "还看不出什么是平常的：同一件事要在两周里至少四天说到才算。")
    lines += ["", "每天从你的话里摘到的（时间是你那句话的时间）："]
    for key in sorted(state["days"], reverse=True):
        seen = (state["days"][key] or {}).get("seen") or {}
        marks = "；".join(f"{kind} {'、'.join(seen[kind])}" for kind in KINDS if seen.get(kind))
        lines.append(f"{key[5:]}：{marks or '没有摘到'}")
    return "\n".join(lines) + "\n"


# -- once a day --------------------------------------------------------------------

_tried: dict[Path, datetime] = {}
_running = threading.Lock()


def due(notes: RoutineNotes, state: dict, now: datetime) -> bool:
    if (his_day(now) - timedelta(days=1)).isoformat() in state["days"]:
        return False
    tried = _tried.get(notes.path)
    return tried is None or now - tried >= RETRY


def gather(notes: RoutineNotes, now: datetime, ask, *, read=None) -> int:
    """Mark the days not yet read. Returns how many days were filled in."""

    state = notes.load()
    _tried[notes.path] = now
    last = his_day(now) - timedelta(days=1)
    missing = [
        day
        for day in (last - timedelta(days=back) for back in range(WINDOW - 1, -1, -1))
        if day.isoformat() not in state["days"]
    ]
    if not missing:
        return 0
    by_day = (read or said)(notes.root, missing[0], missing[-1])
    if not by_day and not state["days"]:
        return 0  # he has not talked to her yet: nothing to keep
    filled = 0
    for day in missing:
        messages = by_day.get(day) or []
        if not messages:
            state["days"][day.isoformat()] = {"said": 0, "seen": {}}
            continue
        if ask is None:
            break  # no model to read with: these days wait
        try:
            seen = mark_day(messages, ask)
        except Exception as exc:  # noqa: BLE001 - the model or the line is down: later
            logger.warning("[他的作息] {} 这天没摘成：{}", day, type(exc).__name__)
            break
        state["days"][day.isoformat()] = {"said": len(messages), "seen": seen}
        filled += 1
    oldest = (his_day(now) - timedelta(days=KEPT)).isoformat()
    state["days"] = {key: row for key, row in state["days"].items() if key >= oldest}
    notes.save(state, now)
    if filled:
        logger.info("[他的作息] 摘了 {} 天", filled)
    return filled


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def online_model(conf_path: Path):
    """How to ask the cheap online model; None when it is not set up."""

    try:
        from ..memory.memory_llm_fallback import (
            deepseek_memory_settings,
            deepseek_request_fields,
        )
        from ..usage_functions import MEMORY, record_model_call

        settings = deepseek_memory_settings(conf_path)
    except Exception:  # noqa: BLE001
        return None
    if settings is None or not settings.api_url or not settings.model:
        return None

    def ask(prompt: str) -> str:
        payload = {
            "model": settings.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 800,
            "stream": False,
        }
        payload.update(deepseek_request_fields(settings.model, settings.api_url))
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            settings.api_url,
            data=body,
            headers={
                "Authorization": f"Bearer {settings.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        # The same care as the other memory jobs: his proxy if he set one, and
        # never follow a redirect to another host with the key attached.
        proxies = {"http": settings.proxy_url, "https": settings.proxy_url} if settings.proxy_url else {}
        opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies), _NoRedirect())
        with opener.open(request, timeout=90) as response:
            raw = response.read()
        value = json.loads(raw.decode("utf-8"))
        record_model_call(
            settings.api_url,
            settings.model,
            usage=value.get("usage"),
            request_chars=len(body),
            response_chars=len(raw),
            function=MEMORY,
        )
        return value["choices"][0]["message"]["content"]

    return ask


def gather_in_background(notes: RoutineNotes, now: datetime, conf_path: Path | None = None) -> bool:
    """Read yesterday once it is over. Never holds up the turn in progress."""

    if not due(notes, notes.load(), now) or not _running.acquire(blocking=False):
        return False

    def work():
        try:
            gather(notes, now, online_model(conf_path) if conf_path else None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[他的作息] 摘记出错：{}", type(exc).__name__)
        finally:
            _running.release()

    threading.Thread(target=work, name="own-calendar-routine", daemon=True).start()
    return True
