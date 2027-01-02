"""The watch-together service for one desktop client (MON-98).

Two small loops drive it: the player every 250 ms and ``state.json``
every second. Everything slow (looking at the
picture, asking her, synthesizing, saying a line) runs as a background task,
at most one of each kind at a time, so a tick never waits on the network.

Decisions 15–18 and 21–23 of the spec are implemented here; the request
itself is ``brain.WatchBrain`` and a ready line is ``speaker.LineSpeaker``.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from loguru import logger

from ..prompt_locale import localized_text
from . import prompts
from .diagnostics import gemini_failure_status, watch_notice
from .perception import VideoFile, mmss
from .potplayer import STATUS_PAUSED, STATUS_PLAYING, STATUS_STOPPED
from .settings import (
    AFTER_CHAT_WAIT_SECONDS,
    AWAKE_NOTICE_SECONDS,
    BIG_SEEK_SECONDS,
    CHAT_RECENT_SECONDS,
    CLOSED_END_SECONDS,
    DUCK_RESTORE_EXTRA_SECONDS,
    END_MARGIN_SECONDS,
    END_FACE_DELAY_SECONDS,
    EVENT_LINE_MAX_DELAY_SECONDS,
    F8_MAX_WAIT_SECONDS,
    MANUAL_END_NO_TURN_SECONDS,
    AUTOSAVE_SECONDS,
    MIN_WATCHED_FOR_RECORD_SECONDS,
    MISSING_FILE_NOTICE_SECONDS,
    PAUSE_EVENT_SECONDS,
    PLAYBACK_TIMEOUT_EXTRA_SECONDS,
    PLAYER_POLL_SECONDS,
    REFLEX_LINE_CLEARANCE_SECONDS,
    REFLEX_OFFSET_SECONDS,
    REFLEX_HOLD_SECONDS,
    REST_FACE_DELAY_SECONDS,
    RELEASE_LEAD_SECONDS,
    SEEK_SETTLE_SECONDS,
    SEEK_TOLERANCE_SECONDS,
    START_EVENT_QUIET_SECONDS,
    STATE_POLL_SECONDS,
    SUMMARY_FALLBACK_SLICES,
    WatchSettings,
)
from .speaker import send_line
from .speech import release_time
from .state import (
    STATE_FILE_NAME,
    read_watching,
    write_json_atomic,
)
from .usage import GeminiMeter

# Set on the task that says a watch line, so the interrupt path knows it.
WATCH_TASK_FLAG = "_rinne_watch_delivery"
# After the film ends, the end line gets this long before the record is left.
END_LINE_MAX_WAIT_SECONDS = 120.0

REFLEX_EXPRESSIONS = {
    "搞笑": "happy",
    "吓人": "surprised",
    "感人": "gentle",
    "尴尬": "awkward",
    "温馨": "gentle",
    "温情": "gentle",
    "福利": "shy",
}
PENDING_STATUSES = ("synth", "ready")
LIVE_STATUSES = ("synth", "ready", "speaking", "said")


def reflex_expression(mood: str, react: int, minimum: int = 1) -> str | None:
    if react < minimum:
        return None
    if mood == "讨厌":
        return "angry" if react >= 3 else "dissatisfaction"
    return REFLEX_EXPRESSIONS.get(mood)


class Clock:
    """Monotonic seconds, wall time and sleep; tests replace all four."""

    def monotonic(self) -> float:
        return time.monotonic()

    def wall_ms(self) -> int:
        return int(time.time() * 1000)

    def now(self) -> datetime:
        return datetime.now().astimezone()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class Budget:
    """Chances to speak: a start, one more per refill of real playback, a cap."""

    def __init__(self, start: int, refill_seconds: float, maximum: int) -> None:
        self.maximum = max(0, int(maximum))
        self.available = min(max(0, int(start)), self.maximum)
        self.refill_seconds = float(refill_seconds)
        self.played = 0.0
        self._next_refill = self.refill_seconds

    def add_played(self, seconds: float) -> None:
        if seconds <= 0:
            return
        self.played += seconds
        while self.refill_seconds > 0 and self.played >= self._next_refill:
            self.available = min(self.maximum, self.available + 1)
            self._next_refill += self.refill_seconds

    def take(self) -> bool:
        if self.available <= 0:
            return False
        self.available -= 1
        return True

    def give_back(self) -> None:
        self.available = min(self.maximum, self.available + 1)


@dataclass
class PlannedLine:
    id: int
    kind: str  # "window", or an event: start, pause, seek_forward, seek_backward, end
    text: str
    expression: str
    at: float  # film time she chose, or the position at the event
    release: float  # film time to start talking (window lines)
    version: int
    budget: Budget | None = None  # set when the line used a chance
    seek_token: int = 0
    pause_token: int = 0
    event_at: float = 0.0
    window: int | None = None
    prepared: Any = None
    status: str = "synth"
    reason: str = ""
    spoken_at: float | None = None
    said_text: str = ""

    @property
    def time(self) -> float:
        return self.spoken_at if self.spoken_at is not None else self.at

    def summary(self) -> dict:
        return dict(
            kind=self.kind,
            window=self.window,
            at=mmss(self.at),
            release=mmss(self.release),
            expression=self.expression,
            status=self.status,
            reason=self.reason,
            spoken_at=None if self.spoken_at is None else mmss(self.spoken_at),
            text=self.said_text or self.text,
        )


@dataclass
class Session:
    video: VideoFile
    perceiver: Any
    budget: Budget
    started_at: str
    position: float = 0.0
    status: int = STATUS_STOPPED
    last_at: float | None = None
    watched: list = field(default_factory=list)
    decided: dict = field(default_factory=dict)
    asked_at_played: float | None = None  # played seconds at the last window decision
    decisions: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    events: list = field(default_factory=list)
    pending_events: list = field(default_factory=list)
    seek_version: int = 0
    seek_token: int = 0
    pending_seek: dict | None = None
    paused_since: float | None = None
    pause_token: int = 0
    pause_event_done: bool = False
    near_end: bool = False
    ended: bool = False
    ended_at: float | None = None
    end_reason: str = ""
    finalized: bool = False
    cap_reached: bool = False
    rest_faces: int = 0
    reflexes: int = 0
    last_reflex_at: float | None = None
    ducked: int = 0
    restored: int = 0
    volume_unavailable: bool = False
    f8_waits: int = 0
    brain_rmb: float = 0.0
    brain_usd: float = 0.0
    # The record written while the film is still on (see ``_autosave``).
    saved_at: float | None = None
    record_closed: bool = False
    record_lock: Any = field(default_factory=threading.Lock)
    failed_slices: set[int] = field(default_factory=set)
    reported_perception_issues: set[str] = field(default_factory=set)
    summary: str = ""  # the model's summary of what was watched (MON-348)

    @property
    def title(self) -> str:
        return self.video.title

    @property
    def total(self) -> float:
        return self.video.duration_s

    def add_watched(self, start: float, end: float) -> None:
        if end <= start:
            return
        merged: list[list[float]] = []
        for a, b in sorted([*self.watched, [start, end]]):
            if merged and a <= merged[-1][1] + 0.5:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        self.watched = merged

    @property
    def watched_seconds(self) -> float:
        return sum(b - a for a, b in self.watched)

    def was_watched(self, start: float, end: float) -> bool:
        return any(a < end and b > start for a, b in self.watched)

    def live_lines(self) -> list[PlannedLine]:
        return [line for line in self.lines if line.status in LIVE_STATUSES]

    def last_line_time(self) -> float | None:
        times = [line.time for line in self.live_lines()]
        return max(times) if times else None

    def said_list(self, *, only_said: bool = False) -> list[tuple[float, str]]:
        """Her lines in film order; planned ones count unless ``only_said``."""

        lines = [
            line for line in self.live_lines() if not only_said or line.status == "said"
        ]
        return [
            (line.time, line.said_text or line.text)
            for line in sorted(lines, key=lambda item: item.time)
        ]


class WatchService:
    def __init__(
        self,
        *,
        client_uid: str,
        settings: WatchSettings,
        gemini_model: str,
        check_connection: Callable[[], Awaitable[str]],
        watch_dir: Path,
        player,
        make_perceiver: Callable[[VideoFile], Any],
        brain,
        speaker,
        send: Callable[[str], Awaitable[Any]],
        wait_playback: Callable[[float], Awaitable[dict | None]],
        conversation_tasks: dict,
        store_chat: Callable[[str], Any],
        summarize: Callable[[list[str]], Awaitable[str | None]] | None,
        ledger,
        clock: Clock | None = None,
        language: object = "zh",
        meter: GeminiMeter | None = None,
    ) -> None:
        self.client_uid = client_uid
        self.settings = settings
        self.gemini_model = gemini_model
        self.check_connection = check_connection
        self.supports_watch_notice = False
        self.watch_dir = Path(watch_dir)
        self.state_file = self.watch_dir / STATE_FILE_NAME
        self.sessions_dir = self.watch_dir / "sessions"
        self.player = player
        self.make_perceiver = make_perceiver
        self.brain = brain
        self.speaker = speaker
        self.send = send
        self.wait_playback = wait_playback
        self.conversation_tasks = conversation_tasks
        self.store_chat = store_chat
        self.summarize = summarize
        self.ledger = ledger
        self.meter = meter or GeminiMeter()
        self.clock = clock or Clock()
        self.language = language

        self.watching_flag = False
        self._state_loaded = False
        self._ticked_at: float | None = None
        self.session: Session | None = None
        self._seen_paths: set[str] = set()
        self._closed_since: float | None = None
        self._missing_file: tuple[str, float] | None = None
        self._missing_told: set[str] = set()
        self._title = ""
        self._busy = False
        self._chat_ended_at: float | None = None
        self.last_spoke_at: float | None = None
        self._f8_press_ms: int | None = None
        self._manual_end_ms: int | None = None
        self._turn_after_end = False
        self._last_event_at: float | None = None
        self._brain_task: asyncio.Task | None = None
        self._perception_task: asyncio.Task | None = None
        self._delivery_task: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._loops: list[asyncio.Task] = []
        self._ids = itertools.count(1)
        self._expression_token = 0
        self._awake_at: float | None = None
        self._awake_task: asyncio.Task | None = None
        self._revert: tuple[float, int] | None = None
        self._neutral: tuple[float, int] | None = None
        self._focused = False
        self._face_tasks: set[asyncio.Task] = set()
        self.sessions_written: list[Path] = []

    # ----- hooks used by the conversation code -----

    def watching(self) -> bool:
        return self.watching_flag

    def chat_blocks(self) -> list[str] | None:
        session = self.session
        if not self.watching_flag or session is None or session.ended:
            return None
        position = session.position
        recent = [
            item
            for item in self._slices(session)
            if position - CHAT_RECENT_SECONDS <= item.start < position
        ]
        return prompts.chat_blocks(
            name=session.title,
            playing=session.status == STATUS_PLAYING,
            position=position,
            total=session.total,
            recent=recent,
            said=session.said_list(only_said=True)[-prompts.SAID_LINES :],
            # Only slices already played through: no name before it is heard.
            cast=list(
                session.perceiver.cast_before(
                    int(position // self.settings.segment_seconds)
                ).items()
            ),
            slice_seconds=self.settings.segment_seconds,
            language=self.language,
        )

    def user_spoke(self) -> None:
        """The user typed or finished talking: stop whatever would talk over them."""

        self._turn_after_end = True
        self._invalidate_expression()
        self._focused = False
        self._revert = None
        self._cancel_brain("user_spoke")
        self._drop_event_lines("user_spoke")
        task = self._delivery_task
        if task is not None and not task.done():
            # The new turn waits for this line to finish cleaning up.
            setattr(task, "_rinne_interrupting", True)
            task.cancel()

    def manual_audio_end(self) -> None:
        self._manual_end_ms = self.clock.wall_ms()
        self._turn_after_end = False

    def interrupted(self, task, heard_response: str) -> bool:
        """True when ``task`` says a watch line; what the user heard is recorded here.

        Called before the task is cancelled, so the agent's last reply and the
        history stay untouched by the normal interrupt handling.
        """

        if task is None or not getattr(task, WATCH_TASK_FLAG, False):
            return False
        line = getattr(task, "_rinne_watch_line", None)
        session = getattr(task, "_rinne_watch_session", None)
        if line is not None and line.status == "speaking":
            heard = (heard_response or "").strip()
            if heard:
                self._record_said(session, line, heard)
            else:
                self._drop(line, "interrupted")
        return True

    # ----- loops -----

    async def run(self) -> None:
        self._loops = [
            asyncio.create_task(self._loop(self.state_tick, STATE_POLL_SECONDS)),
            asyncio.create_task(self._loop(self.player_tick, PLAYER_POLL_SECONDS)),
        ]
        try:
            await asyncio.gather(*self._loops)
        except asyncio.CancelledError:
            pass

    async def _loop(self, tick, interval: float) -> None:
        while True:
            try:
                result = tick()
                if asyncio.iscoroutine(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("[陪看] {} 出错：{}", tick.__name__, type(exc).__name__)
            await self.clock.sleep(interval)

    async def stop(self) -> None:
        for task in self._loops:
            task.cancel()
        session, self.session = self.session, None
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if session is not None:
            await self._finalize(session, "stopped", summarize=False)

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ----- the three ticks -----

    def state_tick(self) -> None:
        watching = read_watching(self.state_file)
        if not self._state_loaded:
            # Already ticked when this service started (a reconnect; the runtime
            # unticks a leftover one after a restart): that is no new tick.
            self._state_loaded = True
            self.watching_flag = watching
            return
        if watching == self.watching_flag:
            return
        self.watching_flag = watching
        logger.info("[陪看] 陪看{}", "打勾" if watching else "取消")
        if watching:
            self._ticked_at = self.clock.monotonic()
            self._seen_paths.clear()
            self._missing_file = None
            self._missing_told.clear()
        elif self.session is not None:
            self._end_session("untick")

    def manual_audio_start(self) -> None:
        """The user pressed F8 and started talking; the pet says so over its socket."""

        self._f8_press_ms = self.clock.wall_ms()
        self._turn_after_end = False
        if self.session is not None:
            self.session.f8_waits += 1
        logger.info("[陪看] 用户按了 F8，先等一等")
        self._cancel_brain("f8")
        self._drop_event_lines("f8")

    async def player_tick(self) -> None:
        now = self.clock.monotonic()
        self._track_conversation(now)
        if not self.watching_flag:
            self._end_expression(now)
            return
        snap = await self.player.snapshot(include_path=self.session is None)
        if snap.found and self.session is not None and snap.title_name != self._title:
            snap = await self.player.snapshot(include_path=True)

        session = self.session
        if session is not None:
            if not snap.found:
                session.status = STATUS_STOPPED
                if self._closed_since is None:
                    self._closed_since = now
                if session.near_end:
                    self._on_ended(session, now)
                elif now - self._closed_since >= CLOSED_END_SECONDS:
                    self._end_session("closed")
            else:
                self._closed_since = None
                if snap.path and snap.path != session.video.path:
                    self._end_session("changed")
        if self.session is None and snap.found:
            self._start_session(snap, now)
        session = self.session
        await self._check_missing_file(snap, now)
        self._end_expression(now)
        if session is None:
            return
        if snap.found:
            self._title = snap.title_name
            if not session.ended:
                self._update(session, snap, now)
        self._keep_awake(session, now)
        self._autosave(session, now)
        self._service_lines(session, now)
        self._schedule_work(session, now)
        if session.ended:
            self._maybe_finish(session, now)

    # ----- conversation and “wait a moment” -----

    def _track_conversation(self, now: float) -> None:
        task = self.conversation_tasks.get(self.client_uid)
        busy = bool(
            task is not None
            and not task.done()
            and not getattr(task, WATCH_TASK_FLAG, False)
        )
        if busy and not self._busy:
            self._invalidate_expression()
            self._revert = None
            self._focused = False
        if self._busy and not busy:
            self._chat_ended_at = now
            self.last_spoke_at = now
            if self.session is not None:
                self._schedule_rest(now + REST_FACE_DELAY_SECONDS)
        self._busy = busy

    def waiting(self, now: float | None = None) -> bool:
        now = self.clock.monotonic() if now is None else now
        if self._busy:
            return True
        if (
            self._chat_ended_at is not None
            and now - self._chat_ended_at < AFTER_CHAT_WAIT_SECONDS
        ):
            return True
        return self._f8_waiting()

    def _f8_waiting(self) -> bool:
        press = self._f8_press_ms
        if press is None:
            return False
        now_ms = self.clock.wall_ms()
        end = self._manual_end_ms
        if end is None or end < press:
            if now_ms - press >= F8_MAX_WAIT_SECONDS * 1000:
                self._f8_press_ms = None
                return False
            return True
        if self._turn_after_end or now_ms - end >= MANUAL_END_NO_TURN_SECONDS * 1000:
            # A turn that did start keeps her waiting through ``_busy``.
            self._f8_press_ms = None
            return False
        return True

    def _delivering(self) -> bool:
        return self._delivery_task is not None and not self._delivery_task.done()

    def _keep_awake(self, session: Session, now: float) -> None:
        """The pet cannot see the film: without this she nods off beside it."""

        if session.ended or session.status != STATUS_PLAYING:
            self._awake_at = None  # playing again says so at once
            return
        if self._awake_at is not None and now - self._awake_at < AWAKE_NOTICE_SECONDS:
            return
        if self._awake_task is not None and not self._awake_task.done():
            return
        self._awake_at = now
        self._awake_task = self._spawn(self._send_awake())

    async def _send_awake(self) -> None:
        # Beside her faces and lines, never in their way: a lost one costs nothing.
        try:
            await self.send(json.dumps({"type": "watch-together-awake"}))
        except Exception as exc:  # noqa: BLE001
            logger.debug("[陪看] 没告诉桌宠正在看：{}", type(exc).__name__)

    async def _check_missing_file(self, snap, now: float) -> None:
        """Ticked, but the playing file was moved: say so once, not sit silent."""

        if (
            self.session is not None
            or not snap.found
            or not snap.path
            or "://" in snap.path
            or snap.total_ms <= 0
            or snap.status == STATUS_STOPPED
            or Path(snap.path).is_file()
        ):
            self._missing_file = None
            return
        if self._missing_file is None or self._missing_file[0] != snap.path:
            self._missing_file = (snap.path, now)
            return
        if (
            snap.path in self._missing_told
            or now - self._missing_file[1] < MISSING_FILE_NOTICE_SECONDS
        ):
            return
        self._missing_told.add(snap.path)
        logger.warning("[陪看] 播放器打开的文件不在原来的位置，陪看没有开始")
        try:
            await self.send(json.dumps(watch_notice(
                "start", "proxy_failed",
                modern=self.supports_watch_notice, language=self.language,
            ), ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            logger.debug("[陪看] 没告诉桌宠文件不见了：{}", type(exc).__name__)

    # ----- sessions -----

    def _start_session(self, snap, now: float) -> Session | None:
        if not snap.path or snap.total_ms <= 0 or not Path(snap.path).is_file():
            return None
        if snap.status == STATUS_STOPPED:
            # A film that just ended stays loaded but stopped: nothing is on.
            return None
        video = VideoFile.from_path(snap.path, snap.total_ms / 1000.0)
        session = Session(
            video=video,
            perceiver=self.make_perceiver(video),
            budget=Budget(
                self.settings.budget_start,
                self.settings.budget_refill_seconds,
                self.settings.budget_max,
            ),
            started_at=self.clock.now().isoformat(timespec="seconds"),
            position=snap.position_ms / 1000.0,
            status=snap.status,
            last_at=now,
        )
        self.session = session
        self._awake_at = None
        self._invalidate_expression()
        self._neutral = None
        self._focused = False
        self._schedule_rest(now)
        self._title = snap.title_name
        logger.info("[陪看] 开始一起看")
        if self._cap_hit():
            session.cap_reached = True
        if snap.playing:
            self._on_start(session, now)
        return session

    def _end_session(self, reason: str) -> None:
        session = self.session
        if session is None:
            return
        self.session = None
        self._revert = None
        self._neutral = (
            self.clock.monotonic() + END_FACE_DELAY_SECONDS,
            self._expression_token,
        )
        self._title = ""
        self._cancel_brain(reason)
        if self._perception_task is not None:
            self._perception_task.cancel()
        for line in session.lines:
            if line.status in PENDING_STATUSES:
                self._drop(line, reason)
        session.pending_events.clear()
        session.end_reason = session.end_reason or reason
        logger.info("[陪看] 这次陪看结束：{}", session.end_reason)
        self._spawn(self._finalize(session, session.end_reason))

    def _maybe_finish(self, session: Session, now: float) -> None:
        """After the film ended, leave once the end line had its chance."""

        pending = session.pending_events or any(
            line.kind == "end" and line.status in ("synth", "ready", "speaking")
            for line in session.lines
        )
        asking = self._brain_task is not None and not self._brain_task.done()
        waited = now - (session.ended_at or now)
        if (pending or asking) and waited < END_LINE_MAX_WAIT_SECONDS:
            return
        if self.session is session:
            self._end_session("ended")

    async def _finalize(
        self, session: Session, reason: str, *, summarize: bool = True
    ) -> None:
        if session.finalized:
            return
        session.finalized = True
        session.end_reason = session.end_reason or reason
        if session.watched_seconds >= MIN_WATCHED_FOR_RECORD_SECONDS:
            await self._leave_record(session, summarize)
        self._write_session(session)

    async def _leave_record(self, session: Session, summarize: bool) -> None:
        size = self.settings.segment_seconds
        summaries = [
            f"[{mmss(item.start)}] {item.summary}"
            for item in self._slices(session)
            if item.summary and session.was_watched(item.start, item.start + size)
        ]
        text = None
        over_cap = self.ledger is not None and self.meter.over_cap(
            self.ledger, self.gemini_model, self.clock.now()
        )
        if (
            summarize
            and summaries
            and self.summarize is not None
            and not session.cap_reached
            and not over_cap
        ):
            try:
                text = await self.summarize(summaries)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("[陪看] 看完的概括没做出来：{}", type(exc).__name__)
        # The stand-in below is only the last few slices, not a summary.
        session.summary = text or ""
        if not text:
            separator = localized_text(self.language, "；", "; ", "、")
            text = separator.join(
                item.split("] ", 1)[-1] for item in summaries[-SUMMARY_FALLBACK_SLICES:]
            )
        record = prompts.saved_watch_summary(
            session.title, session.position, session.total, text, self.language
        )
        try:
            self.store_chat(record)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[陪看] 陪看记录没写进聊天记录：{}", type(exc).__name__)

    def _autosave(self, session: Session, now: float) -> None:
        """Keep the record on disk while watching: the backend may be killed.

        It says ``interrupted`` until ``_finalize`` writes the real ending over
        it. The record is copied here and only the writing leaves the loop.
        """

        if (
            session.finalized
            or session.watched_seconds < MIN_WATCHED_FOR_RECORD_SECONDS
            or (
                session.saved_at is not None
                and now - session.saved_at < AUTOSAVE_SECONDS
            )
        ):
            return
        session.saved_at = now
        record = copy.deepcopy(self._session_record(session, "interrupted"))
        self._spawn(asyncio.to_thread(self._save_record, session, record))

    def _write_session(self, session: Session) -> None:
        record = self._session_record(session, session.end_reason)
        self._save_record(session, record, final=True)

    def _save_record(self, session: Session, record: dict, *, final=False) -> None:
        stamp = session.started_at.replace(":", "").replace("-", "")[:15]
        path = self.sessions_dir / f"{stamp}_{session.video.fingerprint[:8]}.json"
        with session.record_lock:
            # A save still on its way must not cover the finished record.
            if session.record_closed:
                return
            session.record_closed = final
            try:
                write_json_atomic(path, record)
            except OSError as exc:
                logger.warning("[陪看] 会话记录没写成：{}", type(exc).__name__)
                return
        if final:
            self.sessions_written.append(path)

    def _session_record(self, session: Session, end_reason: str) -> dict:
        return dict(
            version=1,
            name=session.title,
            started_at=session.started_at,
            ended_at=self.clock.now().isoformat(timespec="seconds"),
            end_reason=end_reason,
            total=round(session.total, 1),
            watched=[[round(a, 1), round(b, 1)] for a, b in session.watched],
            watched_seconds=round(session.watched_seconds, 1),
            summary=session.summary,
            lines=[line.summary() for line in session.lines],
            decisions=session.decisions,
            events=session.events,
            reflexes=session.reflexes,
            rest_faces=session.rest_faces,
            perception_retries=int(getattr(session.perceiver, "perception_retries", 0)),
            perception_recovered=int(
                getattr(session.perceiver, "perception_recovered", 0)
            ),
            volume=dict(
                ducked=session.ducked,
                restored=session.restored,
                unavailable=session.volume_unavailable,
            ),
            f8_waits=session.f8_waits,
            cost=dict(
                perception_rmb=round(
                    float(getattr(session.perceiver, "spent_rmb", 0.0)), 6
                ),
                perception_usd=round(
                    float(getattr(session.perceiver, "spent_usd", 0.0)), 6
                ),
                brain_rmb=round(session.brain_rmb, 6),
                brain_usd=round(session.brain_usd, 6),
            ),
            cap_reached=session.cap_reached,
        )

    # ----- reading the player -----

    def _update(self, session: Session, snap, now: float) -> None:
        if snap.status == STATUS_STOPPED:
            # A stopped player may report 0; only the end matters here.
            session.status = snap.status
            session.last_at = now
            session.paused_since = None
            if session.near_end:
                self._on_ended(session, now)
            return
        if snap.status == STATUS_PLAYING and session.status == STATUS_PAUSED:
            self._schedule_rest(now)
        position = snap.position_ms / 1000.0
        elapsed = max(0.0, now - (session.last_at or now))
        moving = session.status == STATUS_PLAYING and snap.status == STATUS_PLAYING
        previous = session.position
        expected = previous + (elapsed if moving else 0.0)
        if abs(position - expected) > SEEK_TOLERANCE_SECONDS:
            self._on_seek(session, previous, position, now)
        elif position > previous and snap.status == STATUS_PLAYING:
            session.add_watched(previous, position)
            session.budget.add_played(position - previous)
            self._reflexes(session, previous, position, now)
        session.position = position
        session.last_at = now
        session.status = snap.status
        session.near_end = (
            session.total > 0 and position >= session.total - END_MARGIN_SECONDS
        )

        if snap.status == STATUS_PAUSED:
            if session.paused_since is None:
                session.paused_since = now
                session.pause_token += 1
                session.pause_event_done = False
            elif (
                not session.pause_event_done
                and now - session.paused_since >= PAUSE_EVENT_SECONDS
            ):
                session.pause_event_done = True
                self._queue_event(session, "pause", now)
        elif session.paused_since is not None:
            session.paused_since = None
        if snap.status == STATUS_PLAYING and session.video.path not in self._seen_paths:
            self._on_start(session, now)

        seek = session.pending_seek
        if seek is not None and now - seek["at"] >= SEEK_SETTLE_SECONDS:
            session.pending_seek = None
            if abs(seek["to"] - seek["from"]) >= BIG_SEEK_SECONDS:
                kind = "seek_forward" if seek["to"] > seek["from"] else "seek_backward"
                self._queue_event(session, kind, now, seek=(seek["from"], seek["to"]))

    def _on_start(self, session: Session, now: float) -> None:
        self._seen_paths.add(session.video.path)
        if (
            self._ticked_at is not None
            and now - self._ticked_at < START_EVENT_QUIET_SECONDS
        ):
            # Ticking says nothing, so the start chance must not stand in for it.
            session.events.append(dict(kind="start", result="skipped_just_ticked"))
            return
        if (
            self.last_spoke_at is not None
            and now - self.last_spoke_at < START_EVENT_QUIET_SECONDS
        ):
            session.events.append(dict(kind="start", result="skipped_recent_speech"))
            return
        self._queue_event(session, "start", now)

    def _on_ended(self, session: Session, now: float) -> None:
        if session.ended:
            return
        session.ended = True
        session.ended_at = now
        session.end_reason = "ended"
        logger.info("[陪看] 片子放完了")
        self._cancel_brain("ended")
        if self._perception_task is not None:
            self._perception_task.cancel()
        for line in session.lines:
            if line.status in PENDING_STATUSES:
                self._drop(line, "ended")
        session.pending_events.clear()
        self._queue_event(session, "end", now)

    def _on_seek(self, session: Session, start: float, end: float, now: float) -> None:
        jump = end - start
        logger.info("[陪看] 进度从 {} 拖到了 {}", mmss(start), mmss(end))
        session.seek_token += 1
        if jump > 0:
            for line in session.lines:
                if line.kind != "window" or line.status not in PENDING_STATUSES:
                    continue
                if jump >= BIG_SEEK_SECONDS or line.release < end:
                    self._drop(line, "seek")
            if jump >= BIG_SEEK_SECONDS:
                # What was planned no longer fits what they have seen; the
                # windows still ahead get a fresh decision.
                session.seek_version += 1
                self._cancel_brain("seek")
                first = int(end // self.settings.window_seconds)
                for index in [k for k in session.decided if k >= first]:
                    del session.decided[index]
                session.asked_at_played = None
        self._drop_event_lines("seek")
        if session.pending_seek is not None:
            session.pending_seek.update(to=end, at=now)
        elif abs(jump) >= BIG_SEEK_SECONDS:
            session.pending_seek = {"from": start, "to": end, "at": now}

    # ----- chances to speak at events -----

    def _queue_event(
        self, session: Session, kind: str, now: float, *, seek=None
    ) -> None:
        if (
            self._last_event_at is not None
            and now - self._last_event_at < self.settings.event_min_gap_seconds
        ):
            session.events.append(dict(kind=kind, result="skipped_min_gap"))
            return
        if self.waiting(now):
            session.events.append(dict(kind=kind, result="skipped_waiting"))
            return
        self._last_event_at = now
        session.pending_events.append(
            dict(
                kind=kind,
                at=now,
                position=session.position,
                seek_token=session.seek_token,
                pause_token=session.pause_token,
                seek=seek,
            )
        )

    def _event_valid(
        self,
        session: Session,
        kind: str,
        seek_token: int,
        pause_token: int,
        event_at: float,
        now: float,
    ) -> bool:
        if kind == "end":
            return True
        if session.seek_token != seek_token:
            return False
        if kind == "pause":
            return (
                session.status == STATUS_PAUSED and session.pause_token == pause_token
            )
        if now - event_at > EVENT_LINE_MAX_DELAY_SECONDS:
            return False
        return session.status == STATUS_PLAYING and session.pause_token == pause_token

    def _drop_event_lines(self, reason: str) -> None:
        session = self.session
        if session is None:
            return
        for line in session.lines:
            if line.kind != "window" and line.status in PENDING_STATUSES:
                self._drop(line, reason)
        for entry in session.pending_events:
            session.events.append(dict(kind=entry["kind"], result=f"dropped_{reason}"))
        session.pending_events.clear()

    # ----- background work: perception and her decisions -----

    def _cap_hit(self) -> bool:
        if self.ledger is None or not self.meter.over_cap(
            self.ledger, self.gemini_model, self.clock.now()
        ):
            return False
        self._on_cap()
        return True

    def _on_cap(self) -> None:
        # The daily cap only guards against a program bug: she stops looking
        # and deciding without a word, and only the log says why.
        session = self.session
        if session is None or session.cap_reached:
            return
        session.cap_reached = True
        logger.info("[陪看] 今天陪看的花费到上限了，悄悄停下")

    def _schedule_work(self, session: Session, now: float) -> None:
        if getattr(session.perceiver, "cap_reached", False) and not session.cap_reached:
            self._on_cap()
        if session.cap_reached:
            for entry in session.pending_events:
                session.events.append(dict(kind=entry["kind"], result="skipped_cap"))
            session.pending_events.clear()
            return
        if not session.ended and (
            self._perception_task is None or self._perception_task.done()
        ):
            if session.perceiver.next_needed(session.position) is not None:
                self._perception_task = self._spawn(self._perceive(session))
        if self._brain_task is not None and not self._brain_task.done():
            return
        if self.waiting(now):
            return
        while session.pending_events:
            event = session.pending_events.pop(0)
            if not self._event_valid(
                session,
                event["kind"],
                event["seek_token"],
                event["pause_token"],
                event["at"],
                now,
            ):
                session.events.append(
                    dict(kind=event["kind"], result="dropped_changed")
                )
                continue
            self._brain_task = self._spawn(self._ask_event(session, event))
            return
        if session.ended or session.status != STATUS_PLAYING:
            return
        window = self._next_window(session)
        if window is not None:
            self._brain_task = self._spawn(self._ask_window(session, window))

    async def _perceive(self, session: Session) -> None:
        perceiver = session.perceiver
        before = getattr(perceiver, "last_request", None)
        seek_token = session.seek_token
        try:
            await perceiver.step(session.position)
            result = getattr(perceiver, "last_request", None)
            if (
                self.session is session and session.seek_token == seek_token
                and result is not None and result is not before
            ):
                await self._check_perception_streak(session, *result)
        finally:
            if (
                getattr(session.perceiver, "cap_reached", False)
                and self.session is session
            ):
                self._on_cap()

    async def _check_perception_streak(self, session: Session, index: int, record: dict) -> None:
        if record["status"] == "ok":
            session.failed_slices.clear()
            session.reported_perception_issues.clear()
            return
        if index in session.failed_slices:
            return
        session.failed_slices.add(index)
        if len(session.failed_slices) < 3:
            return
        status = gemini_failure_status(record["reason"].rsplit(",", 1)[-1])
        if status not in session.reported_perception_issues:
            await self.send(json.dumps(watch_notice(
                "watching", status, modern=self.supports_watch_notice, language=self.language,
            ), ensure_ascii=False))
            session.reported_perception_issues.add(status)

    def _window_bounds(self, session: Session, index: int) -> tuple[float, float]:
        size = self.settings.window_seconds
        return index * size, min(session.total, index * size + size)

    def _slices_known(self, session: Session, start: float, end: float) -> bool:
        size = self.settings.segment_seconds
        first = int(start // size)
        last = max(first, int(math.ceil(end / size)) - 1)
        last = min(last, max(first, session.perceiver.count - 1))
        return all(
            session.perceiver.known(k) is not None for k in range(first, last + 1)
        )

    def _next_window(self, session: Session) -> int | None:
        size = self.settings.window_seconds
        position = session.position
        count = int(math.ceil(session.total / size)) if session.total > 0 else 0
        current = int(position // size)
        for index in (current, current + 1):
            if index >= count or index in session.decided:
                continue
            start, end = self._window_bounds(session, index)
            if position < start - self.settings.decision_lead_seconds:
                return None
            if self._earliest(session, start, position) >= end:
                result = "no_budget" if session.budget.available <= 0 else "no_room"
                entry = dict(window=index, result=result, position=mmss(position))
                session.decided[index] = entry
                session.decisions.append(entry)
                continue
            if session.budget.available <= 0:
                # Asking now could only end in silence; wait for a new chance.
                return None
            asked = session.asked_at_played
            gap = self.settings.decision_min_gap_seconds
            if asked is not None and session.budget.played - asked < gap:
                # Too soon after the last one. The window stays undecided, so the
                # rest of it can still be used.
                return None
            if not self._slices_known(session, start, end):
                return None
            return index
        return None

    def _earliest(self, session: Session, start: float, position: float) -> float:
        return prompts.earliest_time(
            start,
            position,
            session.last_line_time(),
            offset=self.settings.earliest_offset_seconds,
            min_gap=self.settings.min_gap_seconds,
        )

    def _slices(self, session: Session) -> list[prompts.Slice]:
        return prompts.slices_from_records(session.perceiver.records.values())

    def _cast(self, session: Session, until: float) -> list[tuple[str, str]]:
        index = int(until // self.settings.segment_seconds) + 1
        return list(session.perceiver.cast_before(index).items())

    def _watched_slices(self, session: Session, position: float) -> list[prompts.Slice]:
        size = self.settings.segment_seconds
        return [
            item
            for item in self._slices(session)
            if item.start + size <= position + 0.5
            and session.was_watched(item.start, item.start + size)
        ]

    def _speech(self, session: Session) -> list:
        speech = []
        for record in session.perceiver.records.values():
            speech.extend((record or {}).get("speech") or [])
        return speech

    async def _ask_window(self, session: Session, index: int) -> None:
        start, end = self._window_bounds(session, index)
        position = session.position
        earliest = self._earliest(session, start, position)
        size = self.settings.segment_seconds
        slices = self._slices(session)
        blocks = prompts.decision_blocks(
            name=session.title,
            position=position,
            total=session.total,
            watched=self._watched_slices(session, position),
            cast=self._cast(session, end),
            said=session.said_list(),
            before=[s for s in slices if s.start + size > position and s.start < start],
            window=(start, end),
            upcoming=[s for s in slices if start <= s.start < end],
            budget=session.budget.available,
            earliest=earliest,
            language=self.language,
        )
        version = session.seek_version
        entry = dict(
            window=index,
            result="asking",
            position=mmss(position),
            earliest=mmss(earliest),
            budget=session.budget.available,
        )
        session.decided[index] = entry
        session.decisions.append(entry)
        session.asked_at_played = session.budget.played
        try:
            result = await self.brain.ask(blocks, kind="decision")
        except asyncio.CancelledError:
            entry["result"] = "cancelled"
            if session.decided.get(index) is entry:
                del session.decided[index]
            raise
        entry.update(self._brain_entry(session, result))
        if result.error:
            entry["result"] = result.error
            if result.error == "cap":
                self._on_cap()
            return
        reply = prompts.parse_reply(result.reply, self.language)
        entry.update(why=reply.why[:30], problem=reply.problem)
        if not reply.speak:
            entry["result"] = "silent"
            return
        if self.session is not session or session.ended:
            entry["result"] = "dropped_ended"
            return
        if session.seek_version != version:
            entry["result"] = "dropped_seek"
            return
        at, problem = prompts.resolve_at(reply.at, (start, end), earliest)
        if at is None:
            entry["result"] = f"dropped_{problem}"
            return
        if not session.budget.take():
            entry["result"] = "dropped_no_budget"
            return
        line = PlannedLine(
            id=next(self._ids),
            kind="window",
            text=reply.line,
            expression=reply.expression,
            at=at,
            release=release_time(at, self._speech(session)),
            version=version,
            budget=session.budget,
            window=index,
        )
        entry.update(result="planned", at=mmss(at), release=mmss(line.release))
        session.lines.append(line)
        self._spawn(self._synthesize(line))

    async def _ask_event(self, session: Session, event: dict) -> None:
        # The start chance can come before the other episodes have been read.
        await session.perceiver.carried_ready()
        blocks = prompts.event_blocks(
            event=event["kind"],
            name=session.title,
            position=event["position"],
            total=session.total,
            watched=self._watched_slices(session, event["position"]),
            cast=self._cast(session, event["position"]),
            said=session.said_list(),
            seek=event["seek"],
            language=self.language,
        )
        entry = dict(
            kind=event["kind"], result="asking", position=mmss(event["position"])
        )
        session.events.append(entry)
        try:
            result = await self.brain.ask(blocks, kind="event")
        except asyncio.CancelledError:
            entry["result"] = "cancelled"
            raise
        entry.update(self._brain_entry(session, result))
        if result.error:
            entry["result"] = result.error
            if result.error == "cap":
                self._on_cap()
            return
        reply = prompts.parse_reply(result.reply, self.language)
        entry.update(why=reply.why[:30], problem=reply.problem)
        if not reply.speak:
            entry["result"] = "silent"
            return
        now = self.clock.monotonic()
        if self.session is not session or not self._event_valid(
            session,
            event["kind"],
            event["seek_token"],
            event["pause_token"],
            event["at"],
            now,
        ):
            entry["result"] = "dropped_changed"
            return
        line = PlannedLine(
            id=next(self._ids),
            kind=event["kind"],
            text=reply.line,
            expression=reply.expression,
            at=event["position"],
            release=event["position"],
            version=session.seek_version,
            seek_token=event["seek_token"],
            pause_token=event["pause_token"],
            event_at=event["at"],
        )
        entry["result"] = "planned"
        session.lines.append(line)
        self._spawn(self._synthesize(line))

    def _brain_entry(self, session: Session, result) -> dict:
        rmb = float(getattr(result, "rmb", 0.0) or 0.0)
        usd = float(getattr(result, "usd", 0.0) or 0.0)
        session.brain_rmb += rmb
        session.brain_usd += usd
        return dict(
            route=getattr(result, "route", ""),
            reason=getattr(result, "reason", ""),
            provider=getattr(result, "provider", ""),
            fallback_reason=getattr(result, "fallback_reason", None),
            seconds=round(float(getattr(result, "seconds", 0.0) or 0.0), 2),
            rmb=round(rmb, 6),
            usd=round(usd, 6),
        )

    def _cancel_brain(self, reason: str) -> None:
        task = self._brain_task
        if task is not None and not task.done():
            logger.info("[陪看] 取消正在发的“想一想”：{}", reason)
            task.cancel()

    async def _synthesize(self, line: PlannedLine) -> None:
        prepared = await self.speaker.prepare(line.text, line.expression)
        if line.status != "synth":
            return
        if prepared is None:
            self._drop(line, "synth_failed")
            return
        line.prepared = prepared
        line.status = "ready"

    # ----- saying lines, reflexes -----

    def _drop(self, line: PlannedLine, reason: str) -> None:
        if line.status in ("dropped", "said"):
            return
        if line.budget is not None:
            line.budget.give_back()
        line.status = "dropped"
        line.reason = reason

    def _service_lines(self, session: Session, now: float) -> None:
        self._revert_expression(now)
        position = session.position
        for line in session.lines:
            if line.status not in PENDING_STATUSES:
                continue
            if line.kind == "window":
                if position > line.release + self.settings.stale_drop_seconds:
                    self._drop(line, "stale")
            elif not self._event_valid(
                session,
                line.kind,
                line.seek_token,
                line.pause_token,
                line.event_at,
                now,
            ):
                self._drop(line, "changed")
        if self._delivering() or self.waiting(now):
            return
        for line in session.lines:
            if line.status != "ready":
                continue
            if line.kind == "window" and not (
                session.status == STATUS_PLAYING
                and position >= line.release - RELEASE_LEAD_SECONDS
            ):
                continue
            self._start_delivery(session, line)
            return

    def _start_delivery(self, session: Session, line: PlannedLine) -> None:
        line.status = "speaking"
        line.spoken_at = session.position
        self._invalidate_expression()
        self._focused = False
        self._revert = None
        task = asyncio.create_task(self._deliver(session, line))
        setattr(task, WATCH_TASK_FLAG, True)
        setattr(task, "_rinne_watch_line", line)
        setattr(task, "_rinne_watch_session", session)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self._delivery_task = task
        self.conversation_tasks[self.client_uid] = task

        def release(done: asyncio.Task) -> None:
            if self.conversation_tasks.get(self.client_uid) is done:
                self.conversation_tasks.pop(self.client_uid, None)

        task.add_done_callback(release)

    async def _deliver(self, session: Session, line: PlannedLine) -> None:
        state = dict(original=None, ducked=None, restored=False, audio_sent=False)

        async def restore() -> None:
            if state["ducked"] is None or state["restored"]:
                return
            state["restored"] = True
            current = await self.player.get_volume()
            if current == state["ducked"]:
                if await self.player.set_volume(state["original"]):
                    session.restored += 1

        async def restore_later(delay: float) -> None:
            await self.clock.sleep(delay)
            await restore()

        timer = None
        try:
            original = await self.player.get_volume()
            state["original"] = original
            if original is None:
                if not session.volume_unavailable:
                    session.volume_unavailable = True
                    logger.info("[陪看] 读不到 PotPlayer 音量，这次不调音量")
            elif original > 0:
                target = max(1, round(original * self.settings.duck_volume_ratio))
                if await self.player.set_volume(target):
                    state["ducked"] = target
                    session.ducked += 1
                    timer = asyncio.create_task(
                        restore_later(
                            line.prepared.duration + DUCK_RESTORE_EXTRA_SECONDS
                        )
                    )

            def sent() -> None:
                state["audio_sent"] = True

            await send_line(
                self.send,
                line.prepared,
                self.wait_playback,
                extra_timeout=PLAYBACK_TIMEOUT_EXTRA_SECONDS,
                on_audio_sent=sent,
                on_playback_done=restore,
            )
            self._record_said(session, line, line.prepared.display)
        except asyncio.CancelledError:
            if line.status == "speaking":
                # Cancelled without the pet's interrupt (the user typed, or the
                # session stopped): once the audio went out, she said it.
                if state["audio_sent"]:
                    self._record_said(session, line, line.prepared.display)
                else:
                    self._drop(line, "interrupted")
            raise
        finally:
            if timer is not None:
                timer.cancel()
            try:
                await asyncio.shield(restore())
            except Exception:  # noqa: BLE001
                pass
            self.last_spoke_at = self.clock.monotonic()
            if self.session is session and not session.ended:
                self._schedule_rest(self.last_spoke_at + REST_FACE_DELAY_SECONDS)

    def _record_said(
        self, session: Session | None, line: PlannedLine, text: str
    ) -> None:
        if line.status == "said":
            return
        line.status = "said"
        line.said_text = text
        name = session.title if session is not None else ""
        try:
            self.store_chat(prompts.saved_watch_line(name, line.time, text, self.language))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[陪看] 这句没写进聊天记录：{}", type(exc).__name__)

    def _reflexes(self, session: Session, start: float, end: float, now: float) -> None:
        for record in session.perceiver.records.values():
            if not record or record.get("status") != "ok":
                continue
            for moment in record.get("moments") or []:
                try:
                    at = float(moment.get("t")) + REFLEX_OFFSET_SECONDS
                    react = int(moment.get("react") or 0)
                except (TypeError, ValueError):
                    continue
                if not start < at <= end:
                    continue
                expression = reflex_expression(
                    str(moment.get("mood", "")), react, self.settings.reflex_min_react
                )
                if expression is None or not self._reflex_allowed(session, at, now):
                    continue
                payload = self.speaker.expression_payload(expression)
                if payload is None:
                    continue
                session.reflexes += 1
                session.last_reflex_at = now
                self._invalidate_expression()
                self._focused = False
                self._schedule_rest(now + REFLEX_HOLD_SECONDS[min(3, react)])
                self._send_expression(payload, self._expression_token)
                return

    def _reflex_allowed(self, session: Session, at: float, now: float) -> bool:
        if (
            self.last_spoke_at is not None
            and now - self.last_spoke_at < REST_FACE_DELAY_SECONDS
        ):
            return False
        if (
            session.last_reflex_at is not None
            and now - session.last_reflex_at < self.settings.reflex_min_gap_seconds
        ):
            return False
        if self._delivering() or self.waiting(now):
            return False
        return not any(
            line.status in ("synth", "ready", "speaking")
            and abs(line.release - at) <= REFLEX_LINE_CLEARANCE_SECONDS
            for line in session.lines
        )

    def _schedule_rest(self, due: float) -> None:
        self._revert = (due, self._expression_token)

    def _revert_expression(self, now: float) -> None:
        if self._revert is None:
            return
        due, token = self._revert
        if token != self._expression_token:
            self._revert = None
            return
        if now < due:
            return
        session = self.session
        if (
            session is None
            or session.ended
            or session.status != STATUS_PLAYING
            or self._delivering()
            or self.waiting(now)
        ):
            return
        self._revert = None
        if self._focused:
            return
        payload = self.speaker.expression_payload("focused")
        if payload is not None:
            self._focused = True
            self._send_expression(payload, self._expression_token, rest_session=session)

    def _end_expression(self, now: float) -> None:
        if self._neutral is None:
            return
        due, token = self._neutral
        if token != self._expression_token or self.session is not None or self._busy:
            self._neutral = None
            return
        if now < due:
            return
        self._neutral = None
        if self._delivering() or self.waiting(now):
            return
        payload = self.speaker.expression_payload("neutral")
        if payload is not None:
            self._focused = False
            self._send_expression(payload, self._expression_token)

    def _invalidate_expression(self) -> None:
        self._expression_token += 1
        for task in list(self._face_tasks):
            task.cancel()

    def _send_expression(
        self, payload: dict, token: int, *, rest_session: Session | None = None
    ) -> None:
        async def send_current() -> None:
            if token == self._expression_token:
                await self.send(json.dumps(payload))
                if rest_session is not None:
                    rest_session.rest_faces += 1

        task = self._spawn(send_current())
        self._face_tasks.add(task)
        task.add_done_callback(self._face_tasks.discard)
