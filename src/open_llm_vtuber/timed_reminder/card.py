"""The line “到点叫他” in her private scene card: her own list of agreed times.

She hears an agreement far better than any rule or small model does, and she
already writes a card every turn. The program shows her the list it keeps; she
writes it back with whatever changed.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import re

from ..conversations.attention_slot import split_call_line
from .prompts import CARD_CALL_LINE, CARD_CALL_NONE

_FURTHEST = timedelta(days=60)
_ENTRY = re.compile(
    r"(?:(?P<year>20\d\d)\s*[-/.年]\s*)?(?P<month>\d{1,2})\s*[-/.月]\s*(?P<day>\d{1,2})\s*日?"
    r"\s*(?:[（(][^（）()]{1,5}[）)])?\s*(?P<hour>\d{1,2})\s*[:：]\s*(?P<minute>\d{2})"
    r"\s*(?P<what>[^；;\n]*)"
)


def _days(now: datetime) -> str:
    """She reads clock times well, but counts weekdays wrong without a calendar."""

    names = [f"今天{now:%m-%d}星期{'一二三四五六日'[now.weekday()]}"]
    for ahead in range(1, 8):
        day = now + timedelta(days=ahead)
        names.append(f"{day:%m-%d}星期{'一二三四五六日'[day.weekday()]}")
    return "、".join(names)


def with_call_line(instruction: str, items: list, now: datetime) -> str:
    """The card instruction with a sixth line that carries the current list."""

    kept = "；".join(f"{item.due:%m-%d %H:%M} {item.what or item.phrase}" for item in items)
    line = CARD_CALL_LINE.format(kept=kept or CARD_CALL_NONE, days=_days(now))
    six = instruction.replace("中间五行，", "中间六行，", 1)
    before, after = six.split("没有就写“没有”。\n", 1)
    return f"{before}没有就写“没有”。\n{line}\n{after}"


def read_call_line(card: str | None, now: datetime) -> list[tuple[datetime, str]] | None:
    """What she wants to be woken for, or None when the line is not usable."""

    call = split_call_line(card)[1] if card else None
    if call is None:
        return None
    found = []
    for match in _ENTRY.finditer(call):
        try:
            hour = int(match["hour"])
            due = datetime(
                int(match["year"] or now.year), int(match["month"]), int(match["day"]),
                hour % 24, int(match["minute"]), tzinfo=now.tzinfo,
            ) + timedelta(days=hour // 24)
            if not match["year"] and now - due > timedelta(days=180):
                due = due.replace(year=due.year + 1)
        except ValueError:
            continue
        if due - now <= _FURTHEST:
            found.append((due, match["what"].strip(" ，,。：:")))
    if not found and not call.strip().startswith(("没有", "无")):
        return None  # Something is written there, but not in a form to act on.
    return found
