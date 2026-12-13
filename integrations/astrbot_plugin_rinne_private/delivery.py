"""Best-effort input status and paced QQ bubbles, independent of AstrBot."""

import asyncio
from contextlib import suppress
import math


async def set_input_status(bot, sender_id):
    if bot is None:
        raise ConnectionError("onebot_unavailable")
    await bot.call_action("set_input_status", user_id=sender_id, event_type=1)


class PacedDelivery:
    def __init__(
        self,
        send_text,
        input_status,
        *,
        minimum=1.0,
        per_char=0.12,
        maximum=4.0,
        sleep=asyncio.sleep,
        status_observer=None,
    ):
        if (
            not all(math.isfinite(v) and v >= 0 for v in (minimum, per_char, maximum))
            or maximum < minimum
        ):
            raise ValueError("invalid bubble delay settings")
        self.send_text, self.input_status = send_text, input_status
        self.minimum, self.per_char, self.maximum = minimum, per_char, maximum
        self.sleep, self.status_observer = sleep, status_observer
        self.sent = 0
        self.refresh_task = None

    async def _status(self):
        try:
            await asyncio.wait_for(self.input_status(), timeout=2)
        except Exception as exc:
            if self.status_observer:
                self.status_observer(False, type(exc).__name__)
        else:
            if self.status_observer:
                self.status_observer(True, "")

    async def _refresh(self):
        while True:
            await self.sleep(5)
            await self._status()

    async def _stop_refresh(self):
        if self.refresh_task is not None:
            self.refresh_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.refresh_task
            self.refresh_task = None

    async def __aenter__(self):
        self.sent = 0
        await self._status()
        self.refresh_task = asyncio.create_task(
            self._refresh(), name="rinne-qq-input-status"
        )
        return self

    async def __aexit__(self, *args):
        await self._stop_refresh()

    async def send(self, text):
        if not text.strip():
            return False
        await self._status()
        if self.sent:
            await self.sleep(
                min(self.maximum, self.minimum + self.per_char * len(text))
            )
        await self.send_text(text)
        self.sent += 1
        if self.sent == 1:
            await self._stop_refresh()
        return True
