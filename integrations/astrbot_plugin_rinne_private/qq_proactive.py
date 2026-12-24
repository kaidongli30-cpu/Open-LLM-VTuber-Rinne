"""Deterministic private QQ opportunities and draft -> commit -> delivery."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta
import inspect
import math
from pathlib import Path
import random
import time

from .companion_store import read_json, save_json
from .delivery import PacedDelivery, set_input_status
from .sticker_delivery import send_sticker

LOCAL_ZONE = None  # None: this computer's own local time


def day_key(now):
    return (datetime.fromtimestamp(now, LOCAL_ZONE) - timedelta(hours=9)).date().isoformat()


def quiet_hours(now):
    return 3 <= datetime.fromtimestamp(now, LOCAL_ZONE).hour < 9


def next_new_due(activity, jitter, morning_jitter=None):
    due = activity + 3 * 3600 + jitter
    if quiet_hours(due):
        local = datetime.fromtimestamp(due, LOCAL_ZONE).replace(hour=9, minute=0, second=0, microsecond=0)
        due = local.timestamp() + (jitter if morning_jitter is None else morning_jitter)
    return due


def normal_inbound(text, has_media=False):
    value = str(text or "").strip()
    return bool(has_media or value) and not (
        not has_media and value.casefold() in {"over", "/end", "/cancel", "/status", "/drop"}
    )


@dataclass
class ProactiveState:
    day: str = ""
    attempts: int = 0
    followups: int = 0
    new_topics: int = 0
    estimated_cny: float = 0.0
    tokens: int = 0
    wait_user: bool = False
    last_user: float = 0
    last_reply: float = 0
    last_activity: float = 0
    desktop_last_seen: float = 0
    desktop_visible: bool | None = None
    followup_due: float = 0
    followup_used: bool = True
    new_topic_due: float = 0
    revision: int = 0
    blocked_reason: str = ""


def roll_day(state, now):
    if state.day != day_key(now):
        state.day = day_key(now)
        state.attempts = state.followups = state.new_topics = state.tokens = 0
        state.estimated_cny = 0.0


def blocker(state, now, *, enabled, visible, typing=False, pending=False,
            busy=False, receiving=False, already_attempted=False):
    for condition, reason in (
        (not enabled, "off"), (quiet_hours(now), "quiet_hours"),
        (visible, "desktop_visible"), (typing, "typing"), (pending, "pending"),
        (busy or receiving, "busy"), (state.wait_user, "wait_user"),
        (state.attempts > (5 if already_attempted else 4), "daily_attempt_limit"),
    ):
        if condition:
            return reason
    return ""


def opportunity(state, now):
    followup = (not state.followup_used and state.last_reply > 0
                and state.last_user <= state.last_reply
                and state.desktop_last_seen < state.last_reply
                and state.followup_due <= now <= state.last_reply + 1800
                and state.followups < 3)
    if followup:
        return "followup"
    if state.new_topic_due > 0 and now >= state.new_topic_due and state.new_topics < 2:
        return "new_topic"
    return ""


def payload_for(state, now, kind):
    dt = datetime.fromtimestamp(now, LOCAL_ZONE)
    return {"kind": kind, "minutes": max(0, int((now - state.last_reply) // 60)) if kind == "followup" else 0,
            "hours": max(0, int((now - state.last_activity) // 3600)),
            "now_text": "星期" + "一二三四五六日"[dt.weekday()] + dt.strftime(" %H:%M")}


def clean_usage(value):
    value = value if isinstance(value, dict) else {}
    tokens = value.get("tokens", 0)
    money = value.get("estimated_cny", 0)
    return {"tokens": tokens if type(tokens) is int and tokens >= 0 else 0,
            "estimated_cny": float(money) if type(money) in (float, int)
            and math.isfinite(money) and money >= 0 else 0.0}


def validate_events(events):
    if not isinstance(events, list) or not events:
        raise ValueError("invalid_proactive_events")
    count, sticker = 0, False
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("invalid_proactive_event")
        if event.get("type") == "sentence":
            if not isinstance(event.get("text"), str) or not event["text"].strip():
                raise ValueError("invalid_proactive_sentence")
            count += 1
        elif event.get("type") == "sticker":
            if (sticker or not isinstance(event.get("name"), str) or not event["name"].strip()
                    or not isinstance(event.get("file"), str)
                    or type(event.get("after_bubbles")) is not int
                    or event["after_bubbles"] != count):
                raise ValueError("invalid_proactive_sticker")
            sticker = True
        else:
            raise ValueError("invalid_proactive_event")
    return events


async def deliver_events(events, on_first_sent, *, bot, sender_id, store,
                         settings=None, health_store=None):
    """Only a configured recipient; backend paths never become file inputs."""
    if not str(sender_id or "").strip() or bot is None:
        raise ConnectionError("onebot_unavailable")
    settings = settings or {}
    sent = False

    def record_sent():
        nonlocal sent
        if not sent:
            on_first_sent()
            sent = True
        if health_store is not None:
            health_store.record_reply_submitted()

    async def text_send(text):
        result = await bot.call_action("send_private_msg", user_id=sender_id,
                                      message=[{"type": "text", "data": {"text": text}}])
        if isinstance(result, Mapping) and (result.get("status", "ok") != "ok"
                                           or result.get("retcode", 0) != 0):
            raise RuntimeError("proactive_send_failed")
        record_sent()

    async def typing():
        await set_input_status(bot, sender_id)

    async with PacedDelivery(
        text_send, typing, minimum=float(settings.get("bubble_delay_min_seconds", 1)),
        per_char=float(settings.get("bubble_delay_per_char_seconds", .12)),
        maximum=float(settings.get("bubble_delay_max_seconds", 4)),
    ) as delivery:
        for event in events:
            if event["type"] == "sentence":
                await delivery.send(event["text"])
            elif await send_sticker(bot, sender_id, store, event["name"]):
                record_sent()
            else:
                raise RuntimeError("proactive_sticker_unavailable")
    if not sent:
        raise RuntimeError("proactive_nothing_sent")


class QQProactiveScheduler:
    def __init__(self, *, store, controller, bridge, sender_id, visibility, send,
                 clock=time.time, randint=random.randint, sleep=asyncio.sleep, online=None,
                 reminders=False):
        self.store, self.controller, self.bridge = store, controller, bridge
        # Optional "is QQ logged in?" check (sync or async); None means no check.
        self.online = online
        self.reminders = reminders  # agreed times (MON-338)
        self.sender_id, self.visibility, self.send = str(sender_id or "").strip(), visibility, send
        self.clock, self.randint, self.sleep = clock, randint, sleep
        self.path = Path(store.root) / "runtime/qq_proactive_state.json"
        self.state = self._load()
        self.receiving = 0
        self._receiving_ids = {}
        self._visibility_error = ""
        self._tick_lock = asyncio.Lock()
        if not self.state.last_activity:
            self._activity(self.clock())
        self._save()

    def _load(self):
        if not self.path.exists():
            return ProactiveState()
        data = read_json(self.path, None)
        if not isinstance(data, dict):
            raise ValueError("invalid_proactive_state")
        known = {field.name for field in fields(ProactiveState)}
        if not known.issubset(data):
            raise ValueError("incomplete_proactive_state")
        state = ProactiveState(**{key: value for key, value in data.items() if key in known})
        for name in ("attempts", "followups", "new_topics", "tokens", "revision"):
            if type(getattr(state, name)) is not int or getattr(state, name) < 0:
                raise ValueError("invalid_proactive_state")
        for name in ("last_user", "last_reply", "last_activity", "desktop_last_seen",
                     "followup_due", "new_topic_due", "estimated_cny"):
            value = getattr(state, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid_proactive_state")
        if (type(state.wait_user) is not bool or type(state.followup_used) is not bool
                or (state.desktop_visible is not None and type(state.desktop_visible) is not bool)
                or not isinstance(state.day, str) or not isinstance(state.blocked_reason, str)):
            raise ValueError("invalid_proactive_state")
        return state

    def _save(self):
        roll_day(self.state, self.clock())
        save_json(self.path, asdict(self.state))

    def _activity(self, now):
        self.state.last_activity = now
        self.state.new_topic_due = next_new_due(
            now, self.randint(0, 7200), self.randint(0, 7200))

    def inbound_started(self, text="", has_media=False, *, message_id=None, seen=False):
        """Synchronous: call before attachment/download/lock awaits."""
        self.receiving += 1
        in_flight = bool(message_id and self._receiving_ids.get(message_id))
        if message_id:
            self._receiving_ids[message_id] = self._receiving_ids.get(message_id, 0) + 1
        if not seen and not in_flight and normal_inbound(text, has_media):
            now = self.clock()
            self.state.revision += 1
            self.state.last_user = now
            self.state.wait_user = False
            self.state.followup_used = True
            self._activity(now)
            self._save()

    def inbound_finished(self, message_id=None):
        self.receiving = max(0, self.receiving - 1)
        if message_id in self._receiving_ids:
            self._receiving_ids[message_id] -= 1
            if not self._receiving_ids[message_id]:
                del self._receiving_ids[message_id]

    def normal_reply_complete(self):
        now = self.clock()
        self.state.last_reply = now
        self.state.followup_due = now + self.randint(300, 900)
        self.state.followup_used = False
        self._activity(now)
        self._save()

    def _desktop(self, now):
        try:
            visible = bool(self.visibility())
            self._visibility_error = ""
        except Exception as exc:
            # Unknown visibility must not permit a message.
            visible = True
            category = type(exc).__name__
            if self._visibility_error != category:
                self.store.log("proactive_visibility_error", {"error_type": category})
            self._visibility_error = category
        if self.state.desktop_visible != visible:
            self.store.log("desktop_visibility", {"visible": visible})
        was_visible = self.state.desktop_visible
        self.state.desktop_visible = visible
        if visible:
            self.state.desktop_last_seen = now
            self.state.wait_user = False
            self.state.followup_used = True
            self._activity(now)
        elif was_visible:
            # Polling knows the window closed now; silence starts here.
            self._activity(now)

    def _blocked(self, now, attempted=False, own_lock=False):
        controls = self.controller.proactive_blockers(self.sender_id)
        if own_lock:
            controls["busy"] = False
        return blocker(self.state, now, enabled=self.store.switches()["proactive"],
                       visible=self.state.desktop_visible,
                       receiving=bool(self.receiving), already_attempted=attempted,
                       **controls)

    def status_line(self):
        # A status query must not fail because a state file is temporarily busy.
        roll_day(self.state, self.clock())
        state = self.state
        switch = "开" if self.store.switches()["proactive"] else "关"
        return (f"主动找你：{switch}；今天试了 {state.attempts}/5 次，续话 "
                f"{state.followups}/3，新话头 {state.new_topics}/2")

    async def _discard(self, draft_id):
        with suppress(Exception):
            await asyncio.wait_for(
                self.bridge.proactive_discard(self.sender_id, draft_id), timeout=5)

    async def _qq_offline(self):
        """True when QQ is not provably logged in; a failing check counts as offline."""
        if self.online is None:
            return False
        try:
            value = self.online()
            if inspect.isawaitable(value):
                value = await value
            return not value
        except Exception:
            return True

    async def _retract(self, draft_id):
        """Take back a committed reply that never reached QQ; never raises."""
        outcome = "failed"
        try:
            result = await asyncio.wait_for(
                self.bridge.proactive_retract(self.sender_id, draft_id), timeout=10)
            outcome = "removed" if isinstance(result, dict) and result.get("removed") else "not_found"
            # She never said it, so she must not wait for an answer to it.
            self.state.wait_user = False
            self._save()
        except Exception as exc:
            with suppress(Exception):
                self.store.log("proactive_retract_error", {"error_type": type(exc).__name__})
        with suppress(Exception):
            self.store.log("proactive_retract", {"result": outcome})

    async def tick(self):
        if self._tick_lock.locked():
            self._desktop(self.clock())
            self._save()
            return
        async with self._tick_lock:
            await self._tick()

    def _reminder_blocked(self, own_lock=False):
        """An agreed time also counts at night, and whatever today's tally is."""
        controls = self.controller.proactive_blockers(self.sender_id)
        return bool(not self.sender_id or self.state.desktop_visible or self.receiving
                    or controls.get("typing") or controls.get("pending")
                    or (controls.get("busy") and not own_lock))

    async def _remind(self):
        """Say what the two of them agreed on, when the pet is not there to say it."""
        if self._reminder_blocked() or await self._qq_offline():
            return
        revision = self.state.revision
        draft_id, commit_started, sent = None, False, False
        result, why, usage = "error", "draft_failed", {}
        try:
            try:
                draft = await self.bridge.proactive_draft(self.sender_id, kind="reminder")
            except Exception as exc:
                usage = clean_usage(getattr(exc, "usage", None))
                if getattr(exc, "status", None) in (409, 422):
                    result = ""  # Busy, or a backend without reminders: ask again later.
                    return
                raise
            usage = clean_usage(draft.get("usage"))
            if draft.get("status") == "skip":
                result, why = ("skip", "model_skip") if usage["tokens"] else ("", "")
                return
            draft_id = draft["draft_id"]
            events = validate_events(draft.get("events"))
            offline = await self._qq_offline()
            self._desktop(self.clock())
            lock = self.controller.sender_lock(self.sender_id)
            if (offline or lock.locked() or self._reminder_blocked()
                    or self.state.revision != revision):
                result, why = "discarded", "not_now"
                return
            async with lock:
                if self._reminder_blocked(own_lock=True) or self.state.revision != revision:
                    result, why = "discarded", "not_now"
                    return
                commit_started, why = True, "commit_failed"
                await self.bridge.proactive_commit(self.sender_id, draft_id)

                def first_sent():
                    nonlocal sent
                    sent = True
                    self._activity(self.clock())
                    self._save()

                why = "send_failed"
                try:
                    await self.send(events, first_sent)
                except BaseException:
                    if not sent:
                        await self._retract(draft_id)
                    raise
                result, why = "sent", ""
        except asyncio.CancelledError:
            why = "cancelled"
            raise
        except Exception as exc:
            self.store.log("proactive_error", {"kind": "reminder", "reason": why,
                                             "error_type": type(exc).__name__})
        finally:
            if draft_id and not commit_started:
                await self._discard(draft_id)
            if result:
                self.state.tokens += usage.get("tokens", 0)
                self.state.estimated_cny += usage.get("estimated_cny", 0.0)
                self._save()
                self.store.log("proactive_attempt", {"kind": "reminder", "result": result,
                                                    "reason": why, **usage, "sticker": ""})

    async def _tick(self):
        now = self.clock()
        roll_day(self.state, now)
        self._desktop(now)
        if self.reminders:
            await self._remind()
        now = self.clock()
        roll_day(self.state, now)
        reason = self._blocked(now)
        if not self.sender_id:
            reason = "no_recipient"
        if not reason and await self._qq_offline():
            # Nothing can be delivered, so don't pay for a draft; not an attempt.
            reason = "qq_offline"
        if reason:
            if reason != self.state.blocked_reason:
                self.store.log("proactive_blocked", {"reason": reason})
            self.state.blocked_reason = reason
            self._save()
            return
        if self.state.blocked_reason:
            self.store.log("proactive_blocked", {"reason": "eligible"})
            self.state.blocked_reason = ""
        kind = opportunity(self.state, now)
        if not kind:
            self._save()
            return
        revision = self.state.revision
        typing_revision = self.controller.typing_revision(self.sender_id)
        desktop_seen = self.state.desktop_last_seen
        payload = payload_for(self.state, now, kind)
        self.state.attempts += 1
        self.state.followup_used = True
        self.state.new_topic_due = next_new_due(
            now, self.randint(0, 7200), self.randint(0, 7200))
        self._save()  # A crash or failed request still consumes this opportunity.
        draft_id, commit_started = None, False
        result, why, usage, sticker = "error", "draft_failed", {}, ""
        counted = False
        try:
            draft = await self.bridge.proactive_draft(self.sender_id, **payload)
            usage = clean_usage(draft.get("usage"))
            if draft.get("status") == "skip":
                result, why = "skip", "model_skip"
                return
            draft_id = draft["draft_id"]
            events = validate_events(draft.get("events"))
            sticker = next((e["name"] for e in events if e["type"] == "sticker"), "")
            offline = await self._qq_offline()
            now = self.clock()
            roll_day(self.state, now)
            self._desktop(now)
            reason = self._blocked(now, attempted=True)
            if self.controller.typing_revision(self.sender_id) != typing_revision:
                reason = "typing_during_draft"
            if self.state.desktop_last_seen != desktop_seen:
                reason = "desktop_seen_during_draft"
            if self.state.revision != revision:
                reason = "new_message"
            if kind == "followup" and (
                    now > self.state.last_reply + 1800
                    or self.state.desktop_last_seen >= self.state.last_reply):
                reason = reason or "followup_expired"
            if offline and not reason:
                reason = "qq_offline"
            if reason:
                result, why = "discarded", reason
                return
            lock = self.controller.sender_lock(self.sender_id)
            if lock.locked():
                result, why = "discarded", "busy"
                return
            async with lock:
                # No awaits between the final synchronous checks and commit.
                reason = self._blocked(self.clock(), attempted=True, own_lock=True)
                if self.state.revision != revision:
                    reason = "new_message"
                if reason:
                    result, why = "discarded", reason
                    return
                commit_started = True
                why = "commit_failed"
                committed = await self.bridge.proactive_commit(self.sender_id, draft_id)
                if committed.get("status") != "committed":
                    raise ValueError("invalid_commit_status")
                self.state.wait_user = True
                self._save()  # Never replay a committed turn after process loss.

                def first_sent():
                    nonlocal counted
                    if counted:
                        return
                    counted = True
                    if kind == "followup":
                        self.state.followups += 1
                    else:
                        self.state.new_topics += 1
                    self._activity(self.clock())
                    self._save()

                why = "send_failed"
                try:
                    await self.send(events, first_sent)
                except BaseException:
                    if not counted:
                        # Nothing reached QQ: take the reply back out of the history.
                        await self._retract(draft_id)
                    raise
                result, why = "sent", ""
        except asyncio.CancelledError:
            why = "cancelled"
            raise
        except Exception as exc:
            if not usage:
                usage = clean_usage(getattr(exc, "usage", None))
            self.store.log("proactive_error", {"kind": kind, "reason": why,
                                             "error_type": type(exc).__name__})
        finally:
            if draft_id and not commit_started:
                await self._discard(draft_id)
            usage = clean_usage(usage)
            self.state.tokens += usage["tokens"]
            self.state.estimated_cny += usage["estimated_cny"]
            # A user may arrive while HTTP commit/delivery awaits; don't lose it.
            if commit_started and self.state.revision != revision:
                self.state.wait_user = False
            self._save()
            self.store.log("proactive_attempt", {"kind": kind, "result": result, "reason": why,
                                                **usage, "sticker": sticker})

    async def run(self):
        active = None
        try:
            while True:
                try:
                    if active is None or active.done():
                        if active is not None:
                            finished, active = active, None
                            await finished
                        active = asyncio.create_task(
                            self.tick(), name="rinne-private-qq-proactive-attempt")
                    else:
                        # Slow generation must not suspend 30-second observations.
                        self._desktop(self.clock())
                        self._save()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    with suppress(Exception):
                        self.store.log("proactive_loop_error", {"error_type": type(exc).__name__})
                await self.sleep(30)
        finally:
            if active is not None:
                active.cancel()
                with suppress(asyncio.CancelledError):
                    await active
