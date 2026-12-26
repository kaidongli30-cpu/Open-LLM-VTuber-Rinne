"""Rinne listens along and speaks while the song plays (MON-337 B).

A song in the music folder: its place is found by its sound, Gemini has heard
all of it once, and she picks her moments ahead of time. A new song: Gemini
hears it in pieces as it plays, so her words come a little late.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import json
import random
import time
from typing import Any, Awaitable, Callable

from loguru import logger
import numpy as np

from ..watch_together.speaker import send_line
from . import align, moments, prompts, switch, tempo
from .ear import RATE, Heard
from .library import Library, file_stem
from .programs import needs_judging
from .store import TogetherStore
from .takes import QUIET, Key
from .voice import louder

TASK_FLAG = "_rinne_listen_line"
TICK_SECONDS = 0.25
CLIP_SECONDS = 5
AGREE_SECONDS = 1.5  # a place this close to the expected one is the same place
NOT_THIS_SONG = 8  # tries before the sound is taken for something else
LINE_GAP_SECONDS = 25.0
THINK_SECONDS = 40.0  # from asking her to the first moment she may pick
LATE_SECONDS = 4.0
PIECE_SECONDS = 15.0
NEW_LINE_GAP_SECONDS = 45.0
NEW_LATE_SECONDS = 25.0
COUNT_AFTER_SECONDS = 45.0
AFTER_CHAT_SECONDS = 3.0
MANUAL_WAIT_SECONDS = 120.0
# She sways now and then to a song she likes, not all the way through.
PAUSE_SECONDS = 3.0  # a stop this long is a real one, not a click on the bar
SWAY_FIRST_SECONDS = (4.0, 12.0)
SWAY_AGAIN_SECONDS = (22.0, 45.0)
REMEMBER_SECONDS = 600.0  # “刚才那首怎么样” still works this long


@dataclass
class Spoken:
    line: prompts.Line
    late: float
    prepared: Any = None
    status: str = "making"  # making, ready, speaking, said, dropped


@dataclass
class Session:
    key: Key
    name: str
    title: str
    path: Any = None
    total: float = 0.0
    times: int = 0
    mode: str = "unknown"  # unknown, asking, known, new, ignored
    wave: np.ndarray | None = None
    place: float | None = None  # seconds into the song; None while unsure
    guess: tuple[float, float] | None = None
    misses: int = 0
    next_check: float = 0.0
    played: float = 0.0
    counted: bool = False
    playing: bool = False
    notes: prompts.Notes | None = None
    parts: list[prompts.Part] = field(default_factory=list)
    pieces: int = 0
    planned: bool = False
    tries: int = 0
    lines: list[Spoken] = field(default_factory=list)
    ended_at: float | None = None
    like: bool | None = None
    beat: tuple[float, float] | None = None
    changes: list[tuple[float, float]] = field(default_factory=list)
    next_sway: float | None = None
    paused_at: float | None = None
    pause_line: Spoken | None = None

    def said(self) -> list[str]:
        items = [*self.lines, *filter(None, [self.pause_line])]
        return [item.line.text for item in items if item.status == "said"]


class ListenService:
    def __init__(
        self,
        *,
        client_uid: str,
        library: Library,
        store: TogetherStore,
        ear,
        listener,
        judge: Callable[[str], bool | None],
        brain,
        speaker,
        send: Callable[[str], Awaitable[Any]],
        wait_playback: Callable[[float], Awaitable[dict | None]],
        conversation_tasks: dict,
        store_chat: Callable[[str], Any],
        film_on: Callable[[], bool] = lambda: False,
        quieter=None,
        language: object = "zh",
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client_uid, self.library, self.store = client_uid, library, store
        self.ear, self.listener, self.judge = ear, listener, judge
        self.brain, self.speaker = brain, speaker
        self.send, self.wait_playback = send, wait_playback
        self.conversation_tasks, self.store_chat = conversation_tasks, store_chat
        self.film_on, self.language, self.monotonic = film_on, language, monotonic
        self.quieter = quieter
        self.on = False
        self.session: Session | None = None
        self.previous: Session | None = None
        self._tasks: set[asyncio.Task] = set()
        self._checking: asyncio.Task | None = None
        self._thinking: asyncio.Task | None = None
        self._speaking: asyncio.Task | None = None
        self._last_tick, self._next_state = monotonic(), 0.0
        self._busy = False
        self._chat_over = -1e9
        self._manual_since: float | None = None

    # -- what the conversation code asks -----------------------------------------

    def listening(self) -> bool:
        session = self.session
        return bool(
            self.on and session and session.playing and session.mode in ("known", "new")
        )

    def ticked(self) -> bool:
        return switch.is_on(self.library.folder)

    def tick_menu(self, value: bool) -> None:
        switch.set_on(self.library.folder, value)
        self._next_state = 0.0

    def chat_blocks(self) -> list[str] | None:
        if not self.on:
            return None
        now, session, state = self.monotonic(), self.session, "paused"
        if session is None or session.mode not in ("known", "new"):
            session, state = self.previous, "over"
            if session is None or now - (session.ended_at or 0) > REMEMBER_SECONDS:
                return None
        elif session.playing:
            state = "playing"
        place = session.place or session.played
        parts, mood = session.parts, ""
        if session.notes is not None:
            parts = [p for p in session.notes.parts if state == "over" or p.at <= place]
            mood = session.notes.mood if state == "over" else ""
        return prompts.chat_blocks(
            title=session.title, state=state, position=place, parts=parts,
            mood=mood, said=session.said(), language=self.language,
        )

    def user_spoke(self) -> None:
        self._manual_since = None
        if self._thinking is not None and not self._thinking.done():
            self._thinking.cancel()
        task = self._speaking
        if task is not None and not task.done():
            setattr(task, "_rinne_interrupting", True)
            task.cancel()

    def manual_audio_start(self) -> None:
        self._manual_since = self.monotonic()

    def manual_audio_end(self) -> None:
        self._manual_since = None
        self._chat_over = self.monotonic()

    def interrupted(self, task: Any, heard_response: str) -> bool:
        item = getattr(task, TASK_FLAG, None)
        if item is None:
            return False
        session, spoken = item
        if spoken.status == "speaking":
            heard = (heard_response or "").strip()
            if heard:
                self._said(session, spoken, heard)
            else:
                spoken.status = "dropped"
        return True

    # -- running -----------------------------------------------------------------

    async def run(self) -> None:
        while True:
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[陪听] 出错：{}：{}", type(exc).__name__, exc)
            await asyncio.sleep(TICK_SECONDS)

    async def stop(self) -> None:
        self.ear.stop()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.quieter is not None:
            await asyncio.to_thread(self.quieter.close)

    def _spawn(self, work) -> asyncio.Task:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def tick(self) -> None:
        now = self.monotonic()
        passed, self._last_tick = min(1.0, now - self._last_tick), now
        if now >= self._next_state:
            self._next_state = now + 2
            self._turn(switch.is_on(self.library.folder))
        if not self.on:
            return
        self._follow_chat(now)
        heard = None if self.film_on() else self.ear.heard()
        if heard is None:
            if self.session is not None:
                self._leave(now)
            return
        if self.session is None or heard.key != self.session.key:
            if not heard.playing:
                if self.session is not None:
                    self._leave(now)
                return
            self._leave(now)
            self._meet(heard)
        session = self.session
        session.playing = heard.playing
        if heard.playing:
            session.played += passed
            if session.place is not None:
                session.place += passed
        if session.mode == "known":
            self._keep_place(session, heard, now)
            self._plan(session)
        elif session.mode == "new":
            self._hear_piece(session, heard)
        if session.mode in ("known", "new") and not session.counted:
            if session.played >= COUNT_AFTER_SECONDS:
                session.counted = True
                self.store.count(session.name, session.title)
        self._speak_if_due(session, now)
        self._sway_if_due(session, now)
        self._notice_pause(session, now)

    def _turn(self, on: bool) -> None:
        if on == self.on:
            return
        self.on = on
        logger.info("[陪听] {}", "开始陪听" if on else "陪听关了")
        if on:
            self.ear.start()
            return
        self.ear.stop()
        self.session = self.previous = None
        for task in (self._thinking, self._checking):
            if task is not None:
                task.cancel()

    def _leave(self, now: float) -> None:
        session, self.session = self.session, None
        if session is None:
            return
        session.ended_at, session.playing = now, False
        for item in session.lines:
            if item.status in ("making", "ready"):
                item.status = "dropped"
        for task in (self._thinking, self._checking):
            if task is not None and not task.done():
                task.cancel()
        if session.mode in ("known", "new") and session.played >= 20:
            self.previous = session

    # -- which song, and where -----------------------------------------------------

    def _meet(self, heard: Heard) -> None:
        key = heard.key
        title = f"{key.title}（{key.artist}）" if key.artist else key.title
        found = self.library.find(key)
        name = found[0] if found else file_stem(key).casefold()
        session = Session(key, name, title, times=self.store.times(name))
        self.session = session
        if found:
            session.path, session.total = found[1], found[2]
            session.mode = "asking"
            self._spawn(self._load(session))
        elif needs_judging(key.app):
            session.mode = "asking"
            self._spawn(self._judge(session))
        else:
            session.mode = "new"

    async def _load(self, session: Session) -> None:
        try:
            session.wave = await asyncio.to_thread(self.library.wave, session.path)
            session.changes = await asyncio.to_thread(moments.of_song, session.path)
            session.beat = await asyncio.to_thread(tempo.beat, np.asarray(session.wave))
            session.mode = "known"
        except Exception as exc:  # noqa: BLE001
            logger.warning("[陪听] 录音打不开，当成新歌听：{}", type(exc).__name__)
            session.mode = "new"

    async def _judge(self, session: Session) -> None:
        wanted = await asyncio.to_thread(self.judge, session.key.title)
        session.mode = "new" if wanted else "ignored"

    def _keep_place(self, session: Session, heard: Heard, now: float) -> None:
        if not heard.playing or now < session.next_check:
            return
        if self._checking is not None and not self._checking.done():
            return
        clip = heard.last(CLIP_SECONDS)
        if len(clip) < CLIP_SECONDS * RATE:
            return
        clip = clip.astype(np.float32)
        if np.sqrt((clip**2).mean()) < QUIET * 2:
            return
        step = RATE // align.RATE
        small = clip.reshape(-1, step).mean(axis=1) / 32768.0
        self._checking = self._spawn(self._check(session, small, heard.at))

    async def _check(self, session: Session, clip: np.ndarray, at: float) -> None:
        found = await asyncio.to_thread(align.locate, session.wave, clip)
        now = self.monotonic()
        session.next_check = now + 1.5
        if found is None:
            session.misses += 1
            session.guess = None
            if session.place is None and session.misses >= NOT_THIS_SONG:
                logger.info("[陪听] 声音和存好的《{}》对不上，当成新歌听", session.title)
                session.mode = "new"
            elif session.misses >= 3:
                session.place = None  # Lost: say nothing until it is found again.
            return
        session.misses = 0
        place = found.seconds + CLIP_SECONDS + (now - at)
        if session.place is not None and abs(place - session.place) <= AGREE_SECONDS:
            session.place, session.guess = place, None
            session.next_check = now + 8
            return
        # A new place counts once a second look agrees: loops repeat exactly.
        zero = now - place
        if session.guess is None or abs(session.guess[0] - zero) > AGREE_SECONDS:
            session.guess = (zero, now)
            return
        if session.played > 60 and place < 20 and self.session is session:
            self._leave(now)  # Played again from the top: a new time together.
            return
        logger.info("[陪听] 《{}》放到 {}", session.title, prompts.clock(place))
        session.place, session.guess = place, None
        session.next_check = now + 8

    # -- songs she can know ahead ----------------------------------------------------

    def _plan(self, session: Session) -> None:
        if session.planned or session.place is None or session.tries >= 3:
            return
        if self._waiting() or (self._thinking is not None and not self._thinking.done()):
            return
        if session.total - session.place < THINK_SECONDS + 10:
            session.planned = True
            return
        session.tries += 1
        self._thinking = self._spawn(self._think_known(session))

    async def _think_known(self, session: Session) -> None:
        if session.notes is None:
            notes = self.store.notes(session.name, session.total)
            if notes is None:
                notes = await self.listener.song(session.path, session.title)
                if notes is None:
                    return
                self.store.save_notes(session.name, session.title, session.total, notes)
            session.notes = moments.on_time(notes, session.changes)
        if session.place is None:
            return
        earliest = session.place + THINK_SECONDS
        if earliest > session.total - 10:
            session.planned = True
            return
        result = await self.brain.ask(
            prompts.known_blocks(
                title=session.title, notes=session.notes, total=session.total,
                position=session.place, earliest=earliest, times=session.times,
                said=self.store.recent_words(), language=self.language,
            ),
            kind="listen_known",
        )
        lines = prompts.parse_known(
            result.reply, earliest - 5, session.total - 3, LINE_GAP_SECONDS
        )
        if lines is None:
            logger.info("[陪听] 这次没想出话来：{}", result.error or "看不懂回复")
            return
        lines = prompts.close_up(lines, session.notes.parts, earliest - 5)
        session.planned = True
        self._liked(session, prompts.parse_like(result.reply))
        logger.info(
            "[陪听] 《{}》想好 {} 句：{}，用了 {:.0f} 秒，{}", session.title, len(lines),
            "、".join(prompts.clock(line.at) for line in lines), result.seconds,
            {True: "她喜欢", False: "她觉得一般"}.get(session.like, "没说喜不喜欢"),
        )
        for line in lines:
            await self._make(session, line, LATE_SECONDS)
        pause = prompts.parse_pause(result.reply)
        if pause is not None:
            session.pause_line = Spoken(pause, 0.0)
            await self._prepare(session.pause_line)

    # -- songs she hears for the first time --------------------------------------------

    def _hear_piece(self, session: Session, heard: Heard) -> None:
        end = (session.pieces + 1) * PIECE_SECONDS
        if not heard.playing or session.played < end:
            return
        if self._thinking is not None and not self._thinking.done():
            return
        # After a slow answer, go on from now instead of falling further behind.
        session.pieces = int(session.played // PIECE_SECONDS)
        sound = heard.last(PIECE_SECONDS)
        if len(sound) >= 5 * RATE:
            self._thinking = self._spawn(self._think_new(session, sound.copy(), session.played))

    async def _think_new(self, session: Session, sound: np.ndarray, end: float) -> None:
        start = end - len(sound) / RATE
        found = await self.listener.piece(sound, session.title, start, end, session.parts)
        if found is None:
            return
        note, peak = found
        session.parts.append(prompts.Part(max(0.0, start), note))
        spoken = [item for item in session.lines if item.status != "dropped"]
        if peak < 2 or len(spoken) >= prompts.MAX_LINES or self._waiting():
            return
        if spoken and end - spoken[-1].line.at < NEW_LINE_GAP_SECONDS:
            return
        result = await self.brain.ask(
            prompts.new_blocks(
                title=session.title, parts=session.parts, position=end,
                said=self.store.recent_words(), language=self.language,
            ),
            kind="listen_new",
        )
        self._liked(session, prompts.parse_like(result.reply))
        line = prompts.parse_new(result.reply, end)
        if line is not None:
            await self._make(session, line, NEW_LATE_SECONDS)

    # -- swaying -------------------------------------------------------------------------

    def _liked(self, session: Session, like: bool | None) -> None:
        if like is None:
            return
        if like and not session.like:
            session.next_sway = self.monotonic() + random.uniform(*SWAY_FIRST_SECONDS)
        session.like = like

    def _sway_if_due(self, session: Session, now: float) -> None:
        if not session.like or session.next_sway is None or now < session.next_sway:
            return
        speaking = self._speaking is not None and not self._speaking.done()
        lost = session.mode == "known" and session.place is None
        if not session.playing or speaking or lost or self._waiting():
            session.next_sway = now + 3
            return
        session.next_sway = now + random.uniform(*SWAY_AGAIN_SECONDS)
        message: dict[str, Any] = {"type": "listen-together-sway"}
        found = tempo.sway(session.beat, session.place or 0.0)
        if found is not None:
            message["period"], message["delay"] = (round(value, 3) for value in found)
        self._spawn(self._send_sway(message))

    async def _send_sway(self, message: dict) -> None:
        try:
            await self.send(json.dumps(message))
        except Exception as exc:  # noqa: BLE001
            logger.debug("[陪听] 摇摆没发出去：{}", type(exc).__name__)

    # -- speaking ------------------------------------------------------------------------

    async def _make(self, session: Session, line: prompts.Line, late: float) -> None:
        item = Spoken(line, late)
        session.lines.append(item)
        await self._prepare(item)

    async def _prepare(self, item: Spoken) -> None:
        line = item.line
        try:
            item.prepared = await self.speaker.prepare(line.text, line.expression)
            if item.prepared is not None and item.prepared.payload.get("audio"):
                item.prepared.payload = louder(item.prepared.payload)
        finally:
            if item.status == "making":
                item.status = "ready" if item.prepared is not None else "dropped"

    def _follow_chat(self, now: float) -> None:
        task = self.conversation_tasks.get(self.client_uid)
        busy = bool(task and not task.done() and not hasattr(task, TASK_FLAG))
        if self._busy and not busy:
            self._chat_over = now
        self._busy = busy
        if self._manual_since is not None and now - self._manual_since > MANUAL_WAIT_SECONDS:
            self._manual_since = None

    def _waiting(self) -> bool:
        return (
            self._busy
            or self._manual_since is not None
            or self.monotonic() - self._chat_over < AFTER_CHAT_SECONDS
        )

    def _speak_if_due(self, session: Session, now: float) -> None:
        place = session.place if session.mode == "known" else session.played
        if place is None or not session.playing:
            return
        due = None
        for item in session.lines:
            if item.status in ("making", "ready"):
                if place > item.line.at + item.late:
                    item.status = "dropped"
                elif item.status == "ready" and place >= item.line.at and due is None:
                    due = item
        if due is not None:
            self._speak(session, due)

    def _notice_pause(self, session: Session, now: float) -> None:
        """Once per song: the user stopped it halfway, not at its end."""

        if session.playing:
            session.paused_at = None
            return
        if session.paused_at is None:
            session.paused_at = now
        item, place = session.pause_line, session.place
        if item is None or item.status != "ready" or place is None:
            return
        if place > session.total - 12 or not 0 <= now - session.paused_at - PAUSE_SECONDS < 5:
            return
        item.line = replace(item.line, at=place)
        self._speak(session, item)

    def _speak(self, session: Session, due: Spoken) -> None:
        if self._waiting():
            return
        if self._speaking is not None and not self._speaking.done():
            return
        current = self.conversation_tasks.get(self.client_uid)
        if current is not None and not current.done():
            return
        due.status = "speaking"
        task = self._speaking = self._spawn(self._deliver(session, due))
        setattr(task, TASK_FLAG, (session, due))
        self.conversation_tasks[self.client_uid] = task

        def release(done: asyncio.Task) -> None:
            if self.conversation_tasks.get(self.client_uid) is done:
                self.conversation_tasks.pop(self.client_uid, None)

        task.add_done_callback(release)

    async def _deliver(self, session: Session, item: Spoken) -> None:
        sent = []
        # A song that is being recorded right now must not get a dip in it.
        quieter = self.quieter if self.library.knows(session.key) else None
        try:
            if quieter is not None:
                await quieter.down(session.key.app)
            await send_line(
                self.send, item.prepared, self.wait_playback, extra_timeout=8.0,
                on_audio_sent=lambda: sent.append(True),
            )
        finally:
            if quieter is not None:
                quieter.up()
            if item.status == "speaking":
                if sent:
                    self._said(session, item, item.prepared.display)
                else:
                    item.status = "dropped"

    def _said(self, session: Session, item: Spoken, text: str) -> None:
        item.status = "said"
        place = session.place if session.mode == "known" else session.played
        logger.info("[陪听] 说了一句，放到 {}", prompts.clock(place or item.line.at))
        try:
            self.store.remember(session.name, text)
            self.store_chat(
                prompts.saved_line(session.title, item.line.at, text, self.language)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[陪听] 这句没记下来：{}", type(exc).__name__)
