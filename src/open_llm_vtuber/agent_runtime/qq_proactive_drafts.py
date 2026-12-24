"""Isolated proactive drafts; only commit may publish assistant history."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any
from uuid import uuid4


def safe_usage(value: Any) -> dict:
    """Accept numeric accounting only; never expose exception text or prompts."""
    data = value if isinstance(value, dict) else {}
    result = {}
    for key in ("tokens", "question_removed", "calls"):
        item = data.get(key, 0)
        result[key] = max(0, int(item)) if isinstance(item, (int, float)) and math.isfinite(item) else 0
    cost = data.get("estimated_cny", 0)
    result["estimated_cny"] = max(0.0, float(cost)) if isinstance(cost, (int, float)) and math.isfinite(cost) else 0.0
    return result


class ProactiveDraftError(RuntimeError):
    def __init__(self, code: str, *, status_code: int = 409, usage=None):
        super().__init__(code)
        self.code = code
        self.status_code = status_code
        self.usage = safe_usage(usage)


@dataclass
class _Draft:
    sender_id: str
    expires_at: float
    raw_text: str
    usage: dict
    status: str = "draft"
    memory_entry: Any = None
    reminders: tuple = ()


class QqProactiveDrafts:
    def __init__(self, bridge, *, store, generator=None, event_builder=None, clock=time.monotonic):
        self.bridge = bridge
        self.store = store
        self.generator = generator
        self.event_builder = event_builder
        self.clock = clock
        self._drafts: dict[str, _Draft] = {}

    async def _run(self, operation):
        # No await occurs between the check and uncontended acquire: no queue.
        lock = self.bridge._coordinator._lock
        waiters = getattr(lock, "_waiters", None)
        if lock.locked() or (waiters and any(not waiter.cancelled() for waiter in waiters)):
            raise ProactiveDraftError("proactive_busy")
        await lock.acquire()
        try:
            return await operation()
        finally:
            lock.release()

    def _enabled(self):
        if not self.store.switches()["proactive"]:
            raise ProactiveDraftError("proactive_disabled")

    def _lookup(self, sender_id, draft_id):
        draft = self._drafts.get(draft_id)
        if draft is None or draft.sender_id != sender_id:
            raise ProactiveDraftError("proactive_unknown_draft")
        if draft.status == "draft" and self.clock() >= draft.expires_at:
            draft.status = "expired"
            draft.raw_text = ""
        return draft

    def _reminder_service(self):
        from ..timed_reminder.runtime import qq_service
        return qq_service(self.bridge._context)

    async def draft(self, *, sender_id, kind, minutes, hours, now_text):
        """Agreed times (kind “reminder”) have their own switch, not “proactive”."""
        if kind != "reminder":
            return await self._draft(sender_id=sender_id, kind=kind, minutes=minutes,
                                     hours=hours, now_text=now_text)
        service = self._reminder_service()
        taken = []

        def take():
            taken.extend(service.take_due() if service is not None else ())
            return tuple(taken)

        try:
            result = await self._draft(sender_id=sender_id, kind=kind, minutes=minutes,
                                       hours=hours, now_text=now_text, take=take)
        except BaseException:
            if taken:
                service.give_back(taken)
            raise
        if taken and result["status"] == "skip":
            service.finish(taken)  # She saw that it is already done.
        return result

    async def _draft(self, *, sender_id, kind, minutes, hours, now_text, take=None):
        async def execute():
            if take is None:
                self._enabled()
            # Bound private raw-text retention without touching history.
            now = self.clock()
            for key, item in list(self._drafts.items()):
                if now >= item.expires_at:
                    del self._drafts[key]
            if len(self._drafts) >= 1024:
                raise ProactiveDraftError("proactive_draft_capacity")
            reminders = take() if take is not None else ()
            if take is not None and not reminders:
                return {"status": "skip", "draft_id": None, "events": [], "usage": safe_usage(None)}
            extra = {"reminders": reminders} if reminders else {}
            generator = self.generator
            if generator is None:
                from .qq_proactive_brain import generate_proactive_draft
                generator = generate_proactive_draft
            try:
                response = await generator(
                    self.bridge._context, kind=kind, minutes=minutes, hours=hours,
                    now_text=now_text, sticker_store=self.store, **extra,
                )
                usage = safe_usage(response)
                raw = response.get("raw_text", "")
                if not isinstance(raw, str):
                    raise TypeError("invalid draft")
                if "[不发]" in raw:
                    return {"status": "skip", "draft_id": None, "events": [], "usage": usage}
                if self.event_builder is None:
                    from ..private_bridge_routes import qq_reply_events
                    builder = qq_reply_events
                else:
                    builder = self.event_builder
                events = builder(raw, self.store)
                if not events:
                    return {"status": "skip", "draft_id": None, "events": [], "usage": usage}
            except ProactiveDraftError:
                raise
            except Exception as exc:
                usage = safe_usage(getattr(exc, "usage", locals().get("usage")))
                try:
                    self.store.log("proactive_draft_error", {
                        "result": "error", "reason": "proactive_generation_failed",
                        "tokens": usage["tokens"], "estimated_cny": usage["estimated_cny"],
                    })
                except OSError:
                    pass  # Returning accounting must not depend on log availability.
                raise ProactiveDraftError(
                    "proactive_generation_failed", status_code=502, usage=usage,
                ) from None
            draft_id = uuid4().hex
            self._drafts[draft_id] = _Draft(sender_id, self.clock() + 300, raw, usage,
                                            reminders=reminders)
            return {"status": "draft", "draft_id": draft_id, "events": events, "usage": usage}
        return await self._run(execute)

    async def commit(self, *, sender_id, draft_id):
        async def execute():
            draft = self._lookup(sender_id, draft_id)
            if not draft.reminders:
                self._enabled()
            if draft.status == "committed":
                return {"status": "committed"}
            if draft.status != "draft":
                raise ProactiveDraftError("proactive_" + draft.status, usage=draft.usage)
            try:
                handle = self.bridge._history.commit_assistant(
                    draft.raw_text, draft_id=draft_id,
                )
            except Exception:
                raise ProactiveDraftError("proactive_commit_failed", status_code=500, usage=draft.usage) from None
            draft.memory_entry = handle.get("memory_entry") if isinstance(handle, dict) else None
            draft.status = "committed"
            if draft.reminders:
                self._reminder_service().finish(list(draft.reminders))
            draft.raw_text = ""
            return {"status": "committed"}
        return await self._run(execute)

    async def retract(self, *, sender_id, draft_id):
        """Take back a committed draft that never reached QQ (repeat calls are fine)."""
        async def execute():
            draft = self._lookup(sender_id, draft_id)
            if draft.status == "retracted":
                return {"status": "retracted", "removed": False}
            if draft.status != "committed":
                raise ProactiveDraftError("proactive_" + draft.status, usage=draft.usage)
            try:
                removed = self.bridge._history.retract_assistant(
                    draft_id, memory_entry=draft.memory_entry,
                )
            except Exception:
                raise ProactiveDraftError("proactive_retract_failed", status_code=500, usage=draft.usage) from None
            draft.status = "retracted"
            if draft.reminders:
                self._reminder_service().give_back(list(draft.reminders))
            draft.memory_entry = None
            return {"status": "retracted", "removed": bool(removed)}
        return await self._run(execute)

    async def discard(self, *, sender_id, draft_id):
        async def execute():
            draft = self._lookup(sender_id, draft_id)
            if draft.status == "committed":
                raise ProactiveDraftError("proactive_committed", usage=draft.usage)
            if draft.reminders and draft.status == "draft":
                self._reminder_service().give_back(list(draft.reminders), failed=False)
            draft.status = "discarded"
            draft.raw_text = ""
            return {"status": "discarded"}
        return await self._run(execute)
