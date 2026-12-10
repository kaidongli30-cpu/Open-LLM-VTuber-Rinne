"""Run accepted, missing child-event days while the user and GPU are idle."""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from datetime import date
from pathlib import Path
from statistics import median

from loguru import logger

from ..config_manager.daily_child_event import DailyChildEventGenerationConfig
from ..watch_together.state import STATE_FILE_NAME, read_watching, watch_root
from .child_event_activity import activity_path
from .child_event_v24 import writer_settings
from .daily_child_events import (
    ChildEventWorkerLaunch,
    cancellation_claimed,
    claim_publication_gate,
    cleanup_interrupted_worker,
    daily_child_event_publication_status,
    launch_daily_child_event_worker,
    terminate_worker_tree,
    worker_pid_path,
)
from .diary_review import diary_approval_status

FIRST_BACKFILL_DAY = date(2026, 11, 22)
ACTIVITY_POLL_SECONDS = 0.5
BUSY_GPU_RECHECK_SECONDS = 15
GPU_SAMPLE_WINDOW_SECONDS = 60
GPU_BUSY_LOG_SECONDS = 600


def _eligible(day: date, history: Path) -> bool:
    memory_day = day.isoformat()
    if daily_child_event_publication_status(memory_day, history) != "missing":
        return False
    diary = history / "diaries" / f"diary_{memory_day}.txt"
    return diary_approval_status(history, memory_day, diary) in {"approved", "changed"}


def approved_missing_days(history: Path, last_complete_day: date) -> tuple[date, ...]:
    days = []
    for diary in (history / "diaries").glob("diary_????-??-??.txt"):
        try:
            day = date.fromisoformat(diary.stem.removeprefix("diary_"))
        except ValueError:
            continue
        if FIRST_BACKFILL_DAY <= day <= last_complete_day and _eligible(day, history):
            days.append(day)
    return tuple(sorted(days))


def _read_gpu_cards() -> list[tuple[int, int, int]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    cards = []
    for line in result.stdout.splitlines():
        index, utilization, free = map(int, line.split(","))
        if not 0 <= utilization <= 100 or free < 0:
            raise ValueError("invalid nvidia-smi reading")
        cards.append((index, utilization, free))
    if not cards:
        raise ValueError("nvidia-smi reported no cards")
    return cards


class GpuIdleCheck:
    def __init__(self) -> None:
        self.samples: deque[tuple[float, dict[int, int]]] = deque()
        self.next_warning = 0.0

    def sample(self, now: float) -> bool:
        try:
            cards = _read_gpu_cards()
        except FileNotFoundError:
            return True
        except (OSError, ValueError, subprocess.SubprocessError):
            return False

        # Retain about a minute at 15-second intervals, allowing scheduling jitter.
        while self.samples and now - self.samples[0][0] > GPU_SAMPLE_WINDOW_SECONDS + 5:
            self.samples.popleft()
        self.samples.append((now, {index: util for index, util, _ in cards}))
        readings = []
        ready = True
        for index, util, free in cards:
            history = [
                (at, sample[index]) for at, sample in self.samples if index in sample
            ]
            enough_samples = len(history) >= 4 and now - history[0][0] >= 45
            middle = median(value for _, value in history) if enough_samples else None
            ready = ready and enough_samples
            if free < 2048 or (middle is not None and middle >= 60):
                readings.append(
                    f"GPU {index}: 空闲 {free} MiB, 当前 {util}%, 中位数 {middle}"
                )
        if readings and now >= self.next_warning:
            logger.info("[每日子事件] 显卡忙，推迟整理：{}", " | ".join(readings))
            self.next_warning = now + GPU_BUSY_LOG_SECONDS
        return ready and not readings


async def stop_child_event_worker(
    launch: ChildEventWorkerLaunch,
    history: Path,
    work: Path,
    settings: DailyChildEventGenerationConfig,
) -> bool:
    gate = launch.publication_gate
    if gate is None or launch.process.poll() is not None:
        return False
    if not claim_publication_gate(gate, cancel=True) and not cancellation_claimed(gate):
        # The child entered publication. Wait for its rename, verification and result.
        await asyncio.to_thread(launch.process.wait)
        return False

    await asyncio.to_thread(
        terminate_worker_tree,
        launch.process,
        (
            worker_pid_path(launch.result_path, "supervisor"),
            worker_pid_path(launch.result_path, "writer"),
        ),
        entire_group=True,
    )
    await asyncio.to_thread(
        cleanup_interrupted_worker, history, work, launch.memory_day, gate, settings,
        hints_only=launch.hints_only,
    )
    logger.info(
        "[{}] {} 暂停，下次空闲时继续",
        "提起说法" if launch.hints_only else "每日子事件", launch.memory_day,
    )
    return True


class IdleChildEventWorker:
    def __init__(
        self,
        days: Iterable[date],
        history: Path,
        work: Path,
        config_path: Path,
        settings: DailyChildEventGenerationConfig,
        on_started: Callable[[ChildEventWorkerLaunch], None],
        on_finished: Callable[[ChildEventWorkerLaunch], Awaitable[None]],
        on_launch_error: Callable[[date], Awaitable[None]],
        *,
        watch_enabled: bool = True,
        hint_day: date | None = None,
        event_writer_busy: Callable[[], bool] = lambda: False,
        on_backfill_progress: Callable[[str], None] | None = None,
    ) -> None:
        self.days = deque(days)
        self.hint_day = hint_day
        self.hint_days: deque[date] = deque()
        self.event_writer_busy = event_writer_busy
        self.on_backfill_progress = on_backfill_progress if settings.enabled else None
        self._nightly_days: set[date] = set()
        self._backfill = None
        self._backfill_launch: ChildEventWorkerLaunch | None = None
        self._last_backfill_status = ""
        self._backfill_staging_warned = False
        self.history = history
        self.work = work
        self.config_path = config_path
        self.settings = settings
        self.writer = writer_settings(settings, config_path)
        self.online = self.writer.llm_provider != "ollama_llm"
        self.on_started = on_started
        self.on_finished = on_finished
        self.on_launch_error = on_launch_error
        self.launch: ChildEventWorkerLaunch | None = None
        self.started_at = time.time()
        self.activity = activity_path(history)
        self.watch_state = (
            watch_root(history) / STATE_FILE_NAME if watch_enabled else None
        )
        self._stop = asyncio.Event()
        self._next_gpu_check = 0.0
        self._gpu = GpuIdleCheck()
        self._gpu_idle = False

    def _user_is_idle(self) -> bool:
        try:
            last_activity = self.activity.stat().st_mtime
        except FileNotFoundError:
            last_activity = self.started_at
        except OSError:
            return False
        idle_seconds = time.time() - max(self.started_at, last_activity)
        return idle_seconds >= self.settings.wait_for_idle_minutes * 60 and (
            self.watch_state is None or not read_watching(self.watch_state)
        )

    async def _finish(self, *, stop: bool) -> None:
        launch = self.launch
        if launch is None:
            return
        interrupted = stop and await stop_child_event_worker(
            launch, self.history, self.work, self.writer
        )
        self.launch = None
        if launch.publication_gate is not None:
            launch.publication_gate.unlink(missing_ok=True)
        if not interrupted:
            if launch.hints_only:
                self.hint_days.popleft()
            else:
                day = self.days.popleft()
                if self.hint_day is not None and day not in self.hint_days:
                    self.hint_days.append(day)
                    self._nightly_days.add(day)
                await self.on_finished(launch)

    def _report_backfill(self, *, waiting: bool = False) -> None:
        if self.on_backfill_progress is None:
            return
        text = self._backfill.progress(waiting=waiting)
        if text and text != self._last_backfill_status:
            self._last_backfill_status = text
            self.on_backfill_progress(text)

    async def _finish_backfill(self, *, stop: bool) -> None:
        launch = self._backfill_launch
        if launch is None:
            return
        from .flash_hint_backfill_worker import read_backfill_result, request_marker

        interrupted = stop and await stop_child_event_worker(
            launch, self.history, self.work, self.writer
        )
        self._backfill_launch = None
        if launch.publication_gate is not None:
            launch.publication_gate.unlink(missing_ok=True)
        marker = request_marker(launch.result_path)
        status = "interrupted" if interrupted else read_backfill_result(launch.result_path)
        requested = marker.is_file()
        marker.unlink(missing_ok=True)
        if status == "failed":
            raise RuntimeError("old-card backfill child failed internally")
        self._backfill.finish(status, requested=requested)
        self._report_backfill(waiting=status in {"waiting", "interrupted"})

    async def _stop_backfill(self) -> None:
        try:
            await self._finish_backfill(stop=True)
        except Exception as exc:
            logger.warning("[旧卡补提起说法] 停止子进程时出错：{}", type(exc).__name__)

    def _disable_backfill(self, exc: Exception) -> None:
        self.on_backfill_progress = None
        logger.warning("[旧卡补提起说法] 出错，本次开机停止补写：{}", type(exc).__name__)

    async def _tick_backfill(self) -> None:
        from .flash_hint_backfill import scan_backfill
        from .flash_hint_backfill_worker import BackfillBatch, ONLINE_QUIET_SECONDS, recent_input
        from .flash_hint_generation import staging_has_work

        if self._backfill_launch is not None:
            if self._backfill_launch.process.poll() is not None:
                await self._finish_backfill(stop=False)
            elif not self.online and not self._user_is_idle():
                await self._finish_backfill(stop=True)
            return
        if self._stop.is_set() or self.event_writer_busy():
            return
        events = self.history / "events" / "child_events"
        try:
            staging_busy = await asyncio.to_thread(staging_has_work, events)
        except OSError as exc:
            if not self._backfill_staging_warned:
                self._backfill_staging_warned = True
                logger.warning("[旧卡补提起说法] 无法检查暂存区，稍后重试：{}", type(exc).__name__)
            return
        if staging_busy:
            return
        if self._backfill is None:
            scan = await asyncio.to_thread(
                scan_backfill, events, self.work, self.writer.model, self.writer.base_url,
                skip_days=self._nightly_days,
            )
            self._backfill = BackfillBatch(scan, self.online)
            if not scan.cards and (scan.unreadable or scan.blocked):
                logger.info(
                    "[旧卡补提起说法] 无待补卡，读不出 {} 张，待处理 {} 张",
                    scan.unreadable,
                    scan.blocked,
                )
        if not self._backfill.runnable:
            self._report_backfill()
            self.on_backfill_progress = None
            return
        if self.online:
            idle = not recent_input(self.activity, ONLINE_QUIET_SECONDS, since=self.started_at)
        else:
            idle = await self._local_ready()
        if not idle:
            self._report_backfill(waiting=True)
            return
        if self._stop.is_set():
            return
        card = self._backfill.cards[0]
        self._backfill_launch = launch_daily_child_event_worker(
            card.day, self.history, self.work, config_path=self.config_path,
            hints_only=True, online_only=self.online, backfill_card=card.name,
        )
        self._report_backfill()

    async def _local_ready(self) -> bool:
        now = time.monotonic()
        if now >= self._next_gpu_check:
            self._gpu_idle = await asyncio.to_thread(self._gpu.sample, now)
            self._next_gpu_check = now + BUSY_GPU_RECHECK_SECONDS
        return self._gpu_idle and self._user_is_idle()

    async def tick(self) -> None:
        if self.launch is not None:
            if self.launch.process.poll() is not None:
                await self._finish(stop=False)
            elif not self.online and not self._user_is_idle():
                await self._finish(stop=True)
            return
        if not self.days and not self.hint_days:
            if self.on_backfill_progress is not None:
                try:
                    await self._tick_backfill()
                except Exception as exc:
                    self._disable_backfill(exc)
                    await self._stop_backfill()
            return
        if not self.online and not await self._local_ready():
            return
        if self._stop.is_set():
            return
        hints_only = not self.days
        jobs = self.hint_days if hints_only else self.days
        day = jobs[0]
        kwargs = {"online_only": True} if self.online else {}
        if hints_only:
            from .flash_hint_generation import needs_flash_hints, staging_has_work

            if self.event_writer_busy():
                return
            events = self.history / "events" / "child_events"
            try:
                if await asyncio.to_thread(staging_has_work, events):
                    return
                pending = await asyncio.to_thread(needs_flash_hints, events / day.isoformat(), self.work)
            except OSError as exc:
                logger.warning("[提起说法] {} 无法读取已发布的事件卡：{}", day, exc)
                pending = False
            if not pending:
                jobs.popleft()
                return
            if self._stop.is_set() or (not self.online and not self._user_is_idle()):
                return
            kwargs["hints_only"] = True
        elif not _eligible(day, self.history):
            jobs.popleft()
            return
        try:
            self.launch = launch_daily_child_event_worker(
                day, self.history, self.work, config_path=self.config_path, **kwargs
            )
        except OSError as exc:
            logger.error("[每日子事件] {} 后台任务启动失败：{}", day, exc)
            jobs.popleft()
            if not hints_only:
                await self.on_launch_error(day)
        else:
            logger.info(
                "[{}] {} 开始整理，PID={}",
                "提起说法" if hints_only else "每日子事件", day, self.launch.process.pid,
            )
            if not hints_only:
                self.on_started(self.launch)

    def request_stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        try:
            if self.hint_day is not None:
                from .flash_hint_generation import unfinished_nightly_days

                events = self.history / "events" / "child_events"
                days = await asyncio.to_thread(
                    unfinished_nightly_days, events, self.hint_day, self.work,
                )
                if self.on_backfill_progress is not None:
                    try:
                        from .flash_hint_backfill_worker import ownership_marker

                        # Partial old-card backfill keeps its own allowance and retry rules.
                        days = tuple(
                            day for day in days if day == self.hint_day
                            or not ownership_marker(self.work, events / day.isoformat()).exists()
                        )
                    except Exception as exc:
                        self._disable_backfill(exc)
                self._nightly_days.update(days)
                self.hint_days.extend(days)
            while (
                self.days or self.hint_days or self.on_backfill_progress is not None
            ) and not self._stop.is_set():
                await self.tick()
                try:
                    await asyncio.wait_for(self._stop.wait(), ACTIVITY_POLL_SECONDS)
                except asyncio.TimeoutError:
                    pass
        finally:
            try:
                await self._finish(stop=True)
            finally:
                await self._stop_backfill()
