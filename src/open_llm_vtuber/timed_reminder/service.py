"""Hear the times they agree on, wait, and let Rinne speak first.

She keeps the list herself, on one line of her private scene card (``card``).
Only when a turn has no usable card does the code look for times on its own:
“九点我叫你” is taken as said, anything less plain is a question for the local 4B.
When the moment comes she gets an ordinary turn of her own, so it is her brain
that decides how to say it.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import re
from typing import Any, Awaitable, Callable

from loguru import logger

from .card import read_call_line
from .clock import Moment, moments
from .judge import around, called_off_outright, said_outright, spoken
from .prompts import turn_text
from .store import Reminder, ReminderStore

TICK_SECONDS = 1.0
SAME_TIME = timedelta(minutes=6)  # “九点之前” and “九点” are one agreement
TOO_LATE = timedelta(hours=2)  # the pet was closed: after this it is only awkward
QUIET_SECONDS = 4.0  # after a chat turn, before she brings something up
SETTLE_SECONDS = 15.0  # a pet that just opened is not ready to play sound
RECORDING_SECONDS = 120.0
RETRY_SECONDS = 60.0
MAX_TRIES = 3
TAKEN = timedelta(minutes=5)  # how long one side may need to say it
QQ_FIRST = timedelta(seconds=150)  # the pet is hidden: QQ gets to reach him first

_MAY_BE_OVER = re.compile(
    r"不用|不必|不要|别再?叫|别再?喊|别再?提醒|取消|算了|不去|不做|不看|不睡|不抢|改到|改成|改在|改为|推迟|提前|晚点|早点"
    r"|已经|完了|做完|弄完|写完|洗完|买到|抢到|好了|醒|睡不着|没睡着|起来了|回来了|到家"
)
_YES = re.compile(r"^(?:好|嗯|行|可以|ok|没问题|就这样|说定|成|要|那就)", re.IGNORECASE)


def _now() -> datetime:
    return datetime.now().astimezone()


class ReminderService:
    def __init__(
        self,
        *,
        client_uid: str,
        store: ReminderStore,
        judge: Any,
        start_turn: Callable[[str], Awaitable[Any]],
        conversation_tasks: dict,
        now: Callable[[], datetime] = _now,
        away: Callable[[], bool] = lambda: False,
    ) -> None:
        self.client_uid, self.store, self.judge = client_uid, store, judge
        self.start_turn, self.conversation_tasks = start_turn, conversation_tasks
        self.now, self.away = now, away
        self.pending: list[Reminder] = store.load()
        self._offered: list[tuple[Moment, str]] = []
        self._hearing = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self._speaking: asyncio.Task | None = None
        self._quiet_from = now() + timedelta(seconds=SETTLE_SECONDS)
        self._recording_since: datetime | None = None

    def sync(self) -> None:
        if self.store.changed():
            self.pending = self.store.load()

    # -- hearing an agreement ----------------------------------------------------

    def exchange(
        self,
        user: str,
        reply: str,
        at: datetime,
        card: str | None = None,
        shown: list[str] | None = None,
    ) -> None:
        """One finished exchange. Returns at once; the thinking happens after."""

        task = asyncio.create_task(
            self._hear(spoken(user), spoken(reply), at, card, shown or [])
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _hear(
        self, user: str, reply: str, at: datetime, card: str | None, shown: list[str]
    ) -> None:
        async with self._hearing:
            try:
                self.sync()
                listed = read_call_line(card, at)
                if listed is not None:
                    self._offered = []
                    self._follow_her_list(listed, shown, user, reply, at)
                    return
                await self._drop_finished(user)
                await self._take_agreements(user, reply, at)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[定时提醒] 这句没听明白：{}", type(exc).__name__)

    def _follow_her_list(
        self,
        listed: list[tuple[datetime, str]],
        shown: list[str],
        user: str,
        reply: str,
        at: datetime,
    ) -> None:
        """Make the list hers, without losing one she only forgot to copy."""

        now = self.now()
        words = f"用户：{around(user, '', 90)}\n你：{around(reply, '', 90)}"
        plain = {
            his: [m for m in moments(text, at) if said_outright(text, m, his=his)]
            for text, his in ((user, True), (reply, False))
        }
        open_items = [item for item in self.pending if item.due > now]
        for due, what in listed:
            if due <= now:
                continue
            near = [i for i in open_items if abs(i.due - due) <= SAME_TIME]
            item = min(near, key=lambda i: abs(i.due - due), default=None)
            if item is None:  # the same thing at another time
                item = next(
                    (
                        i
                        for i in open_items
                        if what and i.what == what and i.due.isoformat() in shown
                    ),
                    None,
                )
            if item is not None:
                open_items.remove(item)
                if abs(item.due - due) >= timedelta(minutes=1):
                    item.due, item.words = due, words
                item.what, item.missed = what or item.what, 0
                continue
            # She writes whole minutes; “两分钟后叫我” is known to the second.
            exact = [m.due for ms in plain.values() for m in ms]
            due = next((e for e in exact if abs(e - due) <= timedelta(minutes=2)), due)
            self.pending.append(Reminder(due, what, words, at, what=what))
            logger.info("[定时提醒] 她记下了：{:%m-%d %H:%M}", due)
        for item in open_items:
            if item.due.isoformat() not in shown:
                continue
            item.missed += 1
            if item.missed > 1 or _MAY_BE_OVER.search(user):
                self.pending.remove(item)
                logger.info("[定时提醒] {:%m-%d %H:%M} 的她划掉了", item.due)
        self.pending.sort(key=lambda item: item.due)
        self.store.save(self.pending)
        # Her card comes before her reply, so a promise made in the reply itself
        # is not on it yet. His plain “九点叫我” is a net for an empty list.
        for moment in plain[False] + ([] if listed or shown else plain[True]):
            if any(f"{moment.due:%H:%M}" in item.what for item in self.pending):
                continue  # “15:00开场”: already on her list, with an earlier call
            self._add(moment, words, at)

    async def _drop_finished(self, user: str) -> None:
        if not self.pending or not _MAY_BE_OVER.search(user):
            return
        only = len(self.pending) == 1
        for item in list(self.pending):
            over = called_off_outright(item.words, user, only=only)
            if over is None:
                over = await asyncio.to_thread(self.judge.over, item.words, user)
            if over and item in self.pending:
                self.pending.remove(item)
                self.store.save(self.pending)
                logger.info("[定时提醒] {:%H:%M} 的不用叫了", item.due)

    async def _take_agreements(self, user: str, reply: str, at: datetime) -> None:
        offered, self._offered = self._offered, []
        if len(user) <= 8 and _YES.match(user):
            for moment, words in offered:
                self._add(moment, f"{words}\n用户：{user}", at)
        found = [
            (moment, his, said_outright(text, moment, his=his))
            for text, his in ((user, True), (reply, False))
            for moment in moments(text, at)
        ]
        picked: set[str] = set()
        several = len({moment.due for moment, _, _ in found}) > 1
        if several and not all(plainly for _, _, plainly in found):
            phrases = list(dict.fromkeys(moment.phrase for moment, _, _ in found))
            picked = (
                await asyncio.to_thread(self.judge.picked, user, reply, phrases) or set()
            )
        for moment, his, plainly in found:
            words = (
                f"用户：{around(user, moment.phrase, 90)}\n"
                f"你：{around(reply, moment.phrase, 90)}"
            )
            agreed = plainly or moment.phrase in picked
            if not agreed and not several:
                agreed = await asyncio.to_thread(
                    self.judge.agreed, [(user, reply)], moment.phrase, moment.due
                )
            if agreed:
                self._add(moment, words, at)
            elif not his:
                self._offered.append((moment, words))

    def _add(self, moment: Moment, words: str, at: datetime) -> None:
        if moment.due <= self.now():
            return
        for item in self.pending:
            if abs(item.due - moment.due) <= SAME_TIME:
                item.words = words  # The latest words say best what it is about.
                self.store.save(self.pending)
                return
        self.pending.append(Reminder(moment.due, moment.phrase, words, at))
        self.pending.sort(key=lambda item: item.due)
        self.store.save(self.pending)
        logger.info("[定时提醒] 记下了：{:%m-%d %H:%M}（{}）", moment.due, moment.phrase)

    # -- speaking when it comes --------------------------------------------------

    def recording(self, on: bool) -> None:
        """The user is holding the talk key: let him finish first."""

        self._recording_since = self.now() if on else None

    async def run(self) -> None:
        while True:
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[定时提醒] 出错：{}：{}", type(exc).__name__, exc)
            await asyncio.sleep(TICK_SECONDS)

    async def stop(self) -> None:
        tasks = [t for t in (*self._tasks, self._speaking) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def take_due(self) -> list[Reminder]:
        """What is due and nobody is saying yet; it now belongs to the caller."""

        now = self.now()
        self.sync()
        self._drop_stale(now)
        due = [i for i in self.pending if i.due <= now and not self._taken(i, now)]
        for item in due:
            item.taken_at = now
        if due:
            self.store.save(self.pending)
        return due

    def finish(self, items: list[Reminder]) -> None:
        self.sync()
        keys = {(item.due, item.words) for item in items}
        self.pending = [i for i in self.pending if (i.due, i.words) not in keys]
        self.store.save(self.pending)

    def give_back(self, items: list[Reminder], *, failed: bool = True) -> None:
        """Not said after all: try again a little later, but not for ever."""

        self.finish(items)
        for item in items:
            item.tries += failed
            if item.tries < MAX_TRIES:
                wait = timedelta(seconds=RETRY_SECONDS)
                item.taken_at = self.now() - TAKEN + wait
                self.pending.append(item)
        self.pending.sort(key=lambda item: item.due)
        self.store.save(self.pending)

    @staticmethod
    def _taken(item: Reminder, now: datetime) -> bool:
        return item.taken_at is not None and now - item.taken_at < TAKEN

    def _drop_stale(self, now: datetime) -> None:
        stale = [item for item in self.pending if now - item.due > TOO_LATE]
        if stale:
            self.pending = [item for item in self.pending if item not in stale]
            self.store.save(self.pending)
            logger.info("[定时提醒] {} 个时间过去太久，不提了", len(stale))

    def _busy(self, now: datetime) -> bool:
        current = self.conversation_tasks.get(self.client_uid)
        if current is not None and not current.done():
            self._quiet_from = now + timedelta(seconds=QUIET_SECONDS)
        since = self._recording_since
        if since is not None and (now - since).total_seconds() < RECORDING_SECONDS:
            return True
        return now < self._quiet_from

    def tick(self) -> None:
        now = self.now()
        self.sync()
        self._drop_stale(now)
        busy = self._busy(now)
        due = [i for i in self.pending if i.due <= now and not self._taken(i, now)]
        if not due or busy:
            return
        if self._speaking is not None and not self._speaking.done():
            return
        if now - due[0].due < QQ_FIRST and self.away():
            return
        due = self.take_due()
        self._speaking = asyncio.create_task(self._speak(due))

    async def _speak(self, due: list[Reminder]) -> None:
        failed = True
        try:
            await self.start_turn(turn_text(due, self.now()))
            turn = self.conversation_tasks.get(self.client_uid)
            if turn is not None:
                await asyncio.wait({turn})
                # Interrupted by him still counts: he heard her.
                # A turn that ends without a word is a failed request.
                failed = not turn.cancelled() and (
                    turn.exception() is not None or not turn.result()
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[定时提醒] 没说出口：{}", type(exc).__name__)
        if failed:
            self.give_back(due)
            logger.info("[定时提醒] 到点，没说成")
        else:
            self.finish(due)
            logger.info("[定时提醒] 到点，说过了")
