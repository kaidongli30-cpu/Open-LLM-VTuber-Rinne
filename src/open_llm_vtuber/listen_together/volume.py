"""Turn the music down while Rinne speaks, and back up afterwards (MON-337).

Windows keeps a volume for each program and remembers it. So what it was is
written down before it is touched: after a crash in the middle of a line, the
next start puts it back. A volume the user moves meanwhile is theirs and stays.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from loguru import logger

from ..watch_together.state import write_json_atomic

DOWN_SECONDS, UP_SECONDS = 0.3, 0.8
_STEP = 0.03


def _fade(moves: list[tuple[object, float, float]], seconds: float) -> None:
    steps = max(1, round(seconds / _STEP))
    for step in range(1, steps + 1):
        for control, start, end in moves:
            control.set(start + (end - start) * step / steps)
        if step < steps:
            time.sleep(_STEP)


class Quieter:
    """Holds one program's volume down; all Windows calls stay on one thread."""

    def __init__(self, note: Path, level: float, controls=None) -> None:
        self.note, self.level = Path(note), level
        self._controls = controls or _windows_controls
        self._held: list[tuple[object, float, float]] = []
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="listen-volume")
        self._pool.submit(self._recover)

    async def down(self, app: str) -> None:
        await asyncio.wrap_future(self._pool.submit(self._safely, self._down, app))

    def up(self) -> None:
        """Does not wait, so it also works while a line is being cut off."""

        self._pool.submit(self._safely, self._up)

    def close(self) -> None:
        self.up()
        self._pool.shutdown(wait=True)

    def _safely(self, work, *args) -> None:
        try:
            work(*args)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[陪听] 音乐的音量没调成：{}", type(exc).__name__)

    def _down(self, app: str) -> None:
        self._up()
        self._put_back()  # the program may not have been open at the start
        moves = []
        for control in self._controls(app):
            was = control.get()
            if was > 0.01:
                moves.append((control, was, was * self.level))
        if not moves:
            return
        write_json_atomic(
            self.note,
            {"app": app, "held": [[c.name, was, low] for c, was, low in moves]},
        )
        self._held = moves
        _fade(moves, DOWN_SECONDS)

    def _up(self) -> None:
        held, self._held = self._held, []
        if held:
            _fade([(c, low, was) for c, was, low in held if _near(c, low)], UP_SECONDS)
            self.note.unlink(missing_ok=True)

    def _recover(self) -> None:
        self._safely(self._put_back)

    def _put_back(self) -> None:
        if not self.note.is_file():
            return
        left = json.loads(self.note.read_text(encoding="utf-8"))
        before = {name: (was, low) for name, was, low in left["held"]}
        found = False
        for control in self._controls(left["app"]):
            if control.name in before:
                found = True
                was, low = before[control.name]
                # Anywhere between the two: it stopped during the fade.
                if low - 0.02 <= control.get() < was:
                    control.set(was)
        if found:
            self.note.unlink(missing_ok=True)
            logger.info("[陪听] 上次没调回来的音量，调回来了")


def _near(control, value: float) -> bool:
    return abs(control.get() - value) < 0.02


def _windows_controls(app: str) -> list:
    from .mixer import controls
    from .programs import APPS

    return controls(APPS[app].program)
