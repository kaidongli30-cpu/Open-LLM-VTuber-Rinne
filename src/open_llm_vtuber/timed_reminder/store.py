"""The agreed times still to come, kept so a restart does not lose them.

The desktop pet and private QQ run in two processes and share this one list:
each reads it again when the other has changed it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path

from loguru import logger

from ..watch_together.state import write_json_atomic


@dataclass
class Reminder:
    due: datetime
    phrase: str
    words: str  # what the two of them said, for her to pick up again
    made_at: datetime
    what: str = ""  # her own words for it, from the scene card
    missed: int = 0  # times she left it out of the list she was shown
    tries: int = 0
    taken_at: datetime | None = None  # one side is saying it right now


class ReminderStore:
    def __init__(self, history_root: Path) -> None:
        self.path = Path(history_root) / "timed_reminder" / "pending.json"
        self._seen: int | None = None

    def _stamp(self) -> int | None:
        try:
            return self.path.stat().st_mtime_ns
        except OSError:
            return None

    def changed(self) -> bool:
        """Did the other process write since our last load or save?"""

        return self._stamp() != self._seen

    def load(self) -> list[Reminder]:
        self._seen = self._stamp()
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))["reminders"]
            return [
                Reminder(
                    due=datetime.fromisoformat(row["due"]),
                    phrase=row["phrase"],
                    words=row["words"],
                    made_at=datetime.fromisoformat(row["made_at"]),
                    what=row.get("what", ""),
                    missed=int(row.get("missed", 0)),
                    tries=int(row.get("tries", 0)),
                    taken_at=datetime.fromisoformat(row["taken_at"])
                    if row.get("taken_at")
                    else None,
                )
                for row in rows
            ]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("[定时提醒] 记着的时间读不出来：{}", type(exc).__name__)
            return []

    def save(self, items: list[Reminder]) -> None:
        rows = [
            {
                "due": item.due.isoformat(),
                "phrase": item.phrase,
                "words": item.words,
                "made_at": item.made_at.isoformat(),
                "what": item.what,
                "missed": item.missed,
                "tries": item.tries,
                "taken_at": item.taken_at.isoformat() if item.taken_at else None,
            }
            for item in items
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.path, {"version": 1, "reminders": rows})
        self._seen = self._stamp()
