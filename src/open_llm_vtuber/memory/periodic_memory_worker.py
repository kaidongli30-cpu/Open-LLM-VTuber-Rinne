"""Write the completed week and month after the startup diary is approved."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
from queue import SimpleQueue
from threading import Thread

from loguru import logger

from ..prompt_locale import localized_text
from ..official_route.record_storage import process_lock, replace_text
from . import memory_status_report as memory_report
from .message_time_context import memory_day_for_timestamp
from .memory_notification_locale import with_memory_notification_locales


RETRY_LIMIT = 3
WRITING = "正在后台写，不耽误聊天"
WILL_RETRY = "这次没写成，明天开机再试；已有的周记、日记照常能用"
ABANDONED = {
    "weekly": "连着三天没写成，先不写了；这一周照常用日记",
    "monthly": "连着三天没写成，先不写了；这个月照常用周记",
}


def _writing(language="zh"):
    return localized_text(language, WRITING, "Writing in the background. You can keep chatting.",
                 "バックグラウンドで作成中です。そのまま会話できます。")


def _will_retry(language="zh"):
    return localized_text(language, WILL_RETRY, "This attempt failed. We'll retry on the next startup tomorrow. Existing weekly memories and diaries stay available.",
                 "今回は作成できませんでした。明日の起動時に再試行します。既存の週の記録や日記は引き続き使えます。")


def _abandoned(kind, language="zh"):
    if kind == "weekly":
        return localized_text(language, ABANDONED[kind], "Writing failed three days in a row. This week's diaries are still available.",
                     "三日続けて作成できなかったため、いったん終了します。今週の日記はそのまま使えます。")
    return localized_text(language, ABANDONED[kind], "Writing failed three days in a row. This month's weekly memories are still available.",
                 "三日続けて作成できなかったため、いったん終了します。今月の週の記録はそのまま使えます。")


def _ready(language="zh"):
    return localized_text(language, "写好了", "Ready", "作成できました")


class PeriodicMemoryBusy(OSError):
    """Another backend already owns this character's periodic work."""


@dataclass(frozen=True)
class PeriodicJob:
    kind: str
    output_path: Path
    generate: Callable[[datetime], object]


def periodic_work_dir(history_root: Path) -> Path:
    return history_root / ".periodic-memory"


def _jobs(reference_time: datetime) -> tuple[PeriodicJob, PeriodicJob]:
    import monthly_generator
    import weekly_generator

    week_start, week_end = weekly_generator.latest_completed_week(reference_time)
    month_start, _ = monthly_generator.latest_completed_month(reference_time)
    return (
        PeriodicJob(
            "weekly",
            weekly_generator.week_output_path(week_start, week_end),
            weekly_generator.generate_latest_completed_week,
        ),
        PeriodicJob(
            "monthly",
            monthly_generator.month_output_path(month_start),
            monthly_generator.generate_latest_completed_month,
        ),
    )


def _load_attempts(path: Path) -> dict:
    try:
        attempts = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(attempts, dict):
        raise ValueError("invalid periodic attempts ledger")
    return attempts


def _save_attempts(path: Path, attempts: dict) -> None:
    replace_text(path, json.dumps(attempts, ensure_ascii=False, indent=2) + "\n")


def _can_attempt(previous: dict, day: str) -> bool:
    return (
        not previous.get("abandoned_on")
        and previous.get("consecutive", 0) < RETRY_LIMIT
        and previous.get("last_day", "") < day
    )


def _abandon(job, report, attempts, attempt, path, day):
    attempt["abandoned_on"] = day.isoformat()
    _save_attempts(path, attempts)
    message = _abandoned(job.kind)
    memory_report.record_step(report, job.kind, "failed", message)
    logger.warning("[周记、月记] {}：{}", job.output_path.stem, ABANDONED[job.kind])
    return "error", "abandoned"


def _generate_period(job, reference_time, report, attempts, path, day, announce):
    if job.output_path.exists():
        memory_report.record_step(report, job.kind, "skipped")
        return

    key = job.output_path.stem
    previous = attempts.get(key, {})
    today = day.isoformat()
    if not _can_attempt(previous, today):
        if (
            not previous.get("abandoned_on")
            and previous.get("consecutive", 0) >= RETRY_LIMIT
        ):
            # A worker that exits mid-request has already reserved its attempt.
            return _abandon(job, report, attempts, previous, path, day)
        return

    yesterday = (day - timedelta(days=1)).isoformat()
    consecutive = (
        previous.get("consecutive", 0) if previous.get("last_day") == yesterday else 0
    )
    attempt = attempts[key] = {
        "last_day": today,
        "attempts": previous.get("attempts", 0) + 1,
        "consecutive": consecutive + 1,
    }
    _save_attempts(path, attempts)
    memory_report.record_step(report, job.kind, "pending", _writing())
    announce()
    result = None
    try:
        result = job.generate(reference_time)
    except Exception as exc:
        logger.warning("[周记、月记] {}写稿失败：{}", key, type(exc).__name__)

    if job.output_path.is_file():
        attempt["consecutive"] = 0
        _save_attempts(path, attempts)
        memory_report.record_step(report, job.kind, "done", _ready())
        return "success", "ready"
    elif result is not None and result.status == "no_source":
        # Checking a period with no approved source is not a failed model run.
        attempt["consecutive"] = 0
        _save_attempts(path, attempts)
        memory_report.record_step(report, job.kind, "skipped")
    elif attempt["consecutive"] >= RETRY_LIMIT:
        return _abandon(job, report, attempts, attempt, path, day)
    else:
        memory_report.record_step(report, job.kind, "failed", _will_retry())
        logger.warning("[周记、月记] {}：{}", key, WILL_RETRY)
        return "error", "retry"


def _notification(level: str, description) -> dict:
    def heading(language):
        return localized_text(language, "周记、月记整理", "Weekly and monthly memory", "週の記録と月の記録の整理")

    return with_memory_notification_locales({
        "type": "memory-notification",
        "level": level,
        "message": heading("zh"),
        "description": description("zh"),
    }, message=heading, description=description)


def _write_periodic_memories(
    reference_time, work, report, notifications, attempt_clock
):
    announced = False
    outcomes = {}

    def announce():
        nonlocal announced
        if not announced:
            notifications.put(_notification("info", _writing))
            announced = True

    try:
        with process_lock(
            work / "worker.lock", timeout=0, timeout_error=PeriodicMemoryBusy()
        ):
            path = work / "attempts.json"
            attempts = _load_attempts(path)
            day = memory_day_for_timestamp(attempt_clock())
            jobs = _jobs(reference_time)
            if all(
                not job.output_path.exists()
                and _can_attempt(
                    attempts.get(job.output_path.stem, {}), day.isoformat()
                )
                for job in jobs
            ):
                memory_report.record_step(
                    report, "monthly", "pending", "等周记写完再写"
                )
            for job in jobs:
                try:
                    day = memory_day_for_timestamp(attempt_clock())
                    outcome = _generate_period(
                        job, reference_time, report, attempts, path, day, announce
                    )
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    logger.warning(
                        "[周记、月记] {}未完成：{}",
                        job.output_path.stem,
                        type(exc).__name__,
                    )
                    memory_report.record_step(report, job.kind, "failed", _will_retry())
                    outcome = "error", "retry"
                if outcome is not None:
                    outcomes[job.kind] = outcome
    except PeriodicMemoryBusy:
        logger.info("[周记、月记] 已有后台任务在运行")
    except Exception as exc:
        logger.error("[周记、月记] 后台任务未完成：{}", type(exc).__name__)
        for kind in ("weekly", "monthly"):
            memory_report.record_step(report, kind, "failed", _will_retry())
            outcomes[kind] = "error", "retry"

    if outcomes:
        level = (
            "error"
            if any(outcome[0] == "error" for outcome in outcomes.values())
            else "success"
        )
        def description(language):
            names = {
                "weekly": localized_text(language, memory_report.TASK_NAMES["weekly"], "Weekly memory", "週の記録"),
                "monthly": localized_text(language, memory_report.TASK_NAMES["monthly"], "Monthly memory", "月の記録"),
            }
            lines = []
            for kind, (_, outcome) in outcomes.items():
                if outcome == "abandoned":
                    text = _abandoned(kind, language)
                else:
                    text = _ready(language) if outcome == "ready" else _will_retry(language)
                lines.append(f"{names[kind]}｜{text}")
            return "\n".join(lines)

        notifications.put(_notification(level, description))


class PeriodicMemoryWorker(Thread):
    def __init__(self, reference_time, work, report, attempt_clock):
        self.notifications = SimpleQueue()
        super().__init__(
            target=_write_periodic_memories,
            args=(reference_time, work, report, self.notifications, attempt_clock),
            name="periodic-memory",
            daemon=True,
        )


def launch_periodic_memory_worker(
    reference_time: datetime,
    history_root: Path,
    report: memory_report.MemoryStatusReport | None,
    *,
    attempt_clock: Callable[[], datetime] = datetime.now,
) -> PeriodicMemoryWorker:
    worker = PeriodicMemoryWorker(
        reference_time, periodic_work_dir(history_root), report, attempt_clock
    )
    worker.start()
    return worker
