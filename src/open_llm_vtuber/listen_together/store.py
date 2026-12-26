"""What is remembered about songs heard together: notes, times, her words.

Kept beside the recordings, in ``.陪听``; like them it never leaves the user's
computer.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path

from ..watch_together.state import write_json_atomic
from .prompts import Notes, Part

SAME_LENGTH = 2.0
RECENT_SONGS = 5


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


class TogetherStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)

    def _path(self, name: str) -> Path:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:16]
        return self.folder / "笔记" / f"{digest}.json"

    def notes(self, name: str, seconds: float) -> Notes | None:
        """The saved notes, unless the recording was replaced since."""

        data = _read(self._path(name)).get("notes")
        if not data or abs(data["seconds"] - seconds) > SAME_LENGTH:
            return None
        parts = tuple(Part(float(at), str(note)) for at, note in data["parts"])
        return Notes(parts, data["best"], data["mood"])

    def save_notes(self, name: str, title: str, seconds: float, notes: Notes) -> None:
        data = _read(self._path(name))
        data.update(name=name, title=title)
        data["notes"] = {
            "seconds": seconds, "parts": [[p.at, p.note] for p in notes.parts],
            "best": notes.best, "mood": notes.mood,
        }
        write_json_atomic(self._path(name), data)

    def times(self, name: str) -> int:
        return int(_read(self._path(name)).get("together") or 0)

    def count(self, name: str, title: str) -> None:
        data = _read(self._path(name))
        data.update(name=name, title=title, together=int(data.get("together") or 0) + 1)
        data["last"] = datetime.now().astimezone().isoformat(timespec="seconds")
        write_json_atomic(self._path(name), data)

    def recent_words(self) -> list[str]:
        songs = _read(self.folder / "最近说过.json").get("songs") or []
        return [text for song in songs for text in song["said"]]

    def remember(self, name: str, text: str) -> None:
        path = self.folder / "最近说过.json"
        songs = _read(path).get("songs") or []
        if not songs or songs[-1]["name"] != name:
            songs.append({"name": name, "said": []})
        songs[-1]["said"].append(text)
        write_json_atomic(path, {"songs": songs[-RECENT_SONGS:]})
