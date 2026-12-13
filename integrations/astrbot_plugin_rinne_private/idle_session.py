"""Persist private QQ inactivity and seal finished sessions without sending text."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from .core import SessionEnder, StrictOverController


IDLE_SECONDS = 30 * 60
CHECK_SECONDS = 5


def _timestamp(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value > 0:
            return float(value)
    return None


class QQIdleSessionCloser:
    def __init__(
        self,
        *,
        data_root: Path,
        sender_id: str,
        controller: StrictOverController,
        end_session: SessionEnder,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = data_root / "runtime" / "qq_idle_session.json"
        self._sender_id = sender_id
        self._controller = controller
        self._end_session = end_session
        self._clock = clock
        self._check_lock = asyncio.Lock()
        self.last_received_at: float | None = None
        self.closed_received_at: float | None = None
        self.deferred_end = False
        self.active = False
        self._generation = 0
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict) or payload.get("version") != 1:
                raise ValueError("QQ idle session state is invalid")
            self.last_received_at = _timestamp(payload.get("last_received_at"))
            self.closed_received_at = _timestamp(payload.get("closed_received_at"))
            for key in ("last_received_at", "closed_received_at"):
                if payload.get(key) is not None and _timestamp(payload[key]) is None:
                    raise ValueError("QQ idle session timestamp is invalid")
            deferred = payload.get("deferred_end", False)
            if not isinstance(deferred, bool):
                raise ValueError("QQ idle session deferred state is invalid")
            self.deferred_end = deferred
            active = payload.get(
                "active", self.last_received_at != self.closed_received_at
            )
            if not isinstance(active, bool):
                raise ValueError("QQ idle session active state is invalid")
            self.active = active
            return
        # Adopt the real last inbound timestamp on the first deployment, so a
        # plugin restart does not grant an old conversation another 30 minutes.
        health = self.path.with_name("transport_health.json")
        try:
            payload = json.loads(health.read_text(encoding="utf-8-sig"))
            last = datetime.fromisoformat(payload["last_inbound_at"])
            if last.tzinfo is not None:
                self.last_received_at = _timestamp(last.timestamp())
                self.active = self.last_received_at is not None
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(".qq_idle_session.json.tmp")
        payload = {
            "version": 1,
            "last_received_at": self.last_received_at,
            "closed_received_at": self.closed_received_at,
            "deferred_end": self.deferred_end,
            "active": self.active,
        }
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def record_inbound(self) -> int:
        self.last_received_at = self._clock()
        self.active = True
        self._generation += 1
        self._save()
        return self._generation

    def record_manual_end(self, expected_generation: int | None = None) -> None:
        if expected_generation is not None and expected_generation != self._generation:
            # A later receipt must keep its own inactivity deadline, even if it
            # arrived while the manual end request or acknowledgement was sent.
            self.deferred_end = False
            self._save()
            return
        self.closed_received_at = self.last_received_at
        self.deferred_end = False
        self.active = False
        self._save()

    def _is_due(self) -> bool:
        return (
            self.last_received_at is not None
            and self.active
            and (
                self.deferred_end
                or self._clock() - self.last_received_at >= IDLE_SECONDS
            )
        )

    async def check_once(self) -> str:
        async with self._check_lock:
            if not self._is_due():
                return "not_due"
            received_at = self.last_received_at
            generation = self._generation

            def can_end() -> bool:
                nonlocal received_at, generation
                received_at = self.last_received_at
                generation = self._generation
                return self._is_due()

            outcome = await self._controller.end_if_idle(
                sender_id=self._sender_id,
                message_id=f"idle-end-{int(received_at * 1_000_000)}",
                can_end=can_end,
                end_session=self._end_session,
            )
            if outcome == "pending":
                if not self.deferred_end:
                    self.deferred_end = True
                    self._save()
            elif outcome in {"closed", "no_session"}:
                self.closed_received_at = received_at
                self.deferred_end = False
                if self._generation == generation:
                    self.active = False
                self._save()
            return outcome

    async def run(self, warn: Callable[[str], None]) -> None:
        while True:
            try:
                await self.check_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                warn(f"私人 QQ 自动封存暂未完成：{type(exc).__name__}；稍后重试")
                await asyncio.sleep(60)
                continue
            await asyncio.sleep(CHECK_SECONDS)
