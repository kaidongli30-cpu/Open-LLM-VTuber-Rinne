"""In-memory quiet-period scheduling; notices never touch the pending store."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Awaitable, Callable


@dataclass
class _Activity:
    revision: int = 0
    armed: bool = False
    message_at: float = 0.0
    typing_end: float = 0.0
    typing_until: float | None = None
    # The local judge thought the text was unfinished: the longer wait is running.
    extended: bool = False


class QuietSubmitter:
    def __init__(
        self,
        on_due: Callable[[str, int], Awaitable[None]],
        *,
        enabled: bool,
        quiet_seconds: float = 10,
        typing_hold_seconds: float = 20,
        unfinished_wait_seconds: float = 120,
        clock=monotonic,
        sleep=asyncio.sleep,
    ):
        if (
            quiet_seconds <= 0
            or typing_hold_seconds <= 0
            or unfinished_wait_seconds <= 0
        ):
            raise ValueError(
                "quiet, typing hold and unfinished wait seconds must be positive"
            )
        self.enabled = enabled
        self.quiet_seconds = quiet_seconds
        self.typing_hold_seconds = typing_hold_seconds
        # Counted from the last message or typing notice, so never shorter than the normal quiet period.
        self.unfinished_wait_seconds = max(unfinished_wait_seconds, quiet_seconds)
        self.clock, self.sleep, self.on_due = clock, sleep, on_due
        self.activity: dict[str, _Activity] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self._all_tasks: set[asyncio.Task] = set()

    def _state(self, sender):
        return self.activity.setdefault(sender, _Activity())

    def _schedule(self, sender, state):
        old = self.tasks.pop(sender, None)
        if old is not None and old is not asyncio.current_task():
            old.cancel()
        state.revision += 1
        if self.enabled and state.armed:
            task = asyncio.create_task(
                self._wait(sender, state.revision), name="rinne-qq-quiet-submit"
            )
            self.tasks[sender] = task
            self._all_tasks.add(task)
            task.add_done_callback(self._finished)

    def _finished(self, task):
        self._all_tasks.discard(task)
        if not task.cancelled():
            task.exception()

    def message(self, sender):
        state = self._state(sender)
        state.message_at = self.clock()
        state.armed = True
        state.extended = False
        self._schedule(sender, state)

    def typing(self, sender, active):
        state = self._state(sender)
        now = self.clock()
        state.typing_until = now + self.typing_hold_seconds if active else None
        state.typing_end = state.typing_until if active else now
        state.extended = False
        self._schedule(sender, state)

    def extend(self, sender):
        """Keep waiting for the long period; any message or typing notice goes back to the normal timer."""
        state = self._state(sender)
        state.extended = True
        self._schedule(sender, state)

    def is_extended(self, sender):
        state = self._state(sender)
        return self.enabled and state.armed and state.extended

    def seconds_left(self, sender):
        """Seconds until the long wait ends, or None when no long wait is running."""
        if not self.is_extended(sender):
            return None
        return max(0.0, self.deadline(sender) - self.clock())

    def deadline(self, sender):
        state = self._state(sender)
        wait = self.unfinished_wait_seconds if state.extended else self.quiet_seconds
        return max(state.message_at, state.typing_end) + wait

    def is_typing(self, sender):
        until = self._state(sender).typing_until
        return until is not None and self.clock() < until

    def due(self, sender, revision):
        state = self._state(sender)
        return (
            self.enabled
            and state.armed
            and state.revision == revision
            and self.clock() >= self.deadline(sender)
        )

    def cancel(self, sender):
        state = self._state(sender)
        state.armed = False
        state.extended = False
        self._schedule(sender, state)

    async def _wait(self, sender, revision):
        try:
            while self._state(sender).revision == revision:
                delay = self.deadline(sender) - self.clock()
                if delay > 0:
                    await self.sleep(delay)
                    continue
                await self.on_due(sender, revision)
                return
        except asyncio.CancelledError:
            return

    async def close(self):
        tasks = tuple(self._all_tasks)
        for task in tasks:
            task.cancel()
        self.tasks.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
