"""Background compaction of approved diaries, with private-content-free results."""

from __future__ import annotations

import argparse
import errno
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

from .diary_review import load_matching_approval, sha256_file
from .memory_status_report import add_failure_details
from .recent_diary_compaction import (
    RecentDiaryCompaction,
    RecentDiaryCompactionError,
    load_matching_compaction,
    publication_paths,
    publish_compaction,
)


@dataclass(frozen=True)
class RecentDiaryWorkerLaunch:
    process: subprocess.Popen
    memory_day: str
    result_path: Path


class RecentDiaryRunAlreadyActive(RuntimeError):
    """Another process holds this history/day's compaction lock."""


def _memory_day(reference_time: datetime) -> str:
    days_back = 2 if reference_time.hour < 3 else 1
    return (reference_time - timedelta(days=days_back)).date().isoformat()


@contextmanager
def _daily_lock(history_root: Path, memory_day: str) -> Iterator[None]:
    # The OS releases this lock after a crash. Never expire a live model call's
    # lock by age, and never unlink the inode another process may have opened.
    path = history_root / "recent_diary_worker" / "locks" / f"{memory_day}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise RecentDiaryRunAlreadyActive from None
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def publish_recent_diary_compaction(
    history_root: str | Path,
    diary_path: str | Path,
    compaction: RecentDiaryCompaction,
    *,
    source_sha256: str,
) -> None:
    """Stage both files, recheck approval, then publish the manifest last.

    Exclusive links prevent overwriting an existing or newly appeared human
    file. Readers require the manifest, so an unfinished summary is invisible.
    """

    root, diary = Path(history_root), Path(diary_path)
    summary, manifest = publication_paths(root, compaction.memory_day)

    def check_source() -> None:
        if (
            sha256_file(diary) != source_sha256
            or load_matching_approval(root, compaction.memory_day, diary) is None
        ):
            raise RecentDiaryCompactionError("approved_source_changed")
        if summary.exists() or manifest.exists():
            raise RecentDiaryCompactionError("publication_already_exists")

    check_source()
    summary.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=summary.parent) as staging:
        staged_summary, staged_manifest = publish_compaction(staging, diary, compaction)
        check_source()
        summary_linked = False
        try:
            os.link(staged_summary, summary)
            summary_linked = True
            os.link(staged_manifest, manifest)
        except Exception:
            if summary_linked:
                summary.unlink()
            raise


def _run_recent_diary_worker(
    history_root: str | Path,
    reference_time: datetime | None = None,
) -> dict[str, str | int]:
    """Run at most one paid compaction per approved source and history/day."""

    root = Path(history_root).resolve()
    now = reference_time or datetime.now()
    memory_day = _memory_day(now)
    result: dict[str, str | int] = {"memory_day": memory_day}
    diary = root / "diaries" / f"diary_{memory_day}.txt"
    try:
        with _daily_lock(root, memory_day):
            if load_matching_approval(root, memory_day, diary) is None:
                return {**result, "status": "skipped", "reason": "not_approved"}
            existing = load_matching_compaction(root, diary, memory_day)
            if existing is not None:
                return {**result, "status": "existing"}
            if any(path.exists() for path in publication_paths(root, memory_day)):
                return {**result, "status": "skipped", "reason": "existing_files"}

            # Keep the established entry point available for callers and tests.
            from run_server import prepare_recent_diary_context_on_startup

            compaction = prepare_recent_diary_context_on_startup(
                reference_time=now, history_root=root, failure_result=result
            )
            if compaction is None:
                return add_failure_details("diary", {**result, "status": "failed"})
            if (
                load_matching_approval(root, memory_day, diary) is None
                or load_matching_compaction(root, diary, memory_day) is None
            ):
                return add_failure_details(
                    "diary",
                    {**result, "status": "failed", "error": "compaction_unverified"},
                )
            return {
                **result,
                "status": "published",
                "source_character_count": compaction.source_character_count,
                "summary_character_count": compaction.summary_character_count,
            }
    except RecentDiaryRunAlreadyActive:
        return {**result, "status": "already_running"}
    except Exception as exc:
        return add_failure_details(
            "diary",
            {**result, "status": "failed", "error_type": type(exc).__name__},
            exc,
        )


def run_recent_diary_worker(
    history_root: str | Path,
    reference_time: datetime | None = None,
) -> dict[str, str | int | float]:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    started = time.monotonic()
    try:
        result = _run_recent_diary_worker(history_root, reference_time)
    except Exception as exc:
        result = add_failure_details(
            "diary", {"status": "failed", "error_type": type(exc).__name__}, exc
        )
    return {
        **result,
        "started_at": started_at,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_seconds": round(time.monotonic() - started, 3),
    }


def launch_recent_diary_worker(
    history_root: str | Path,
    reference_time: datetime | None = None,
    work_root: str | Path | None = None,
) -> RecentDiaryWorkerLaunch | None:
    """Return after launching a child; never wait for its model or result."""

    root = Path(history_root).resolve()
    now = reference_time or datetime.now()
    memory_day = _memory_day(now)
    diary = root / "diaries" / f"diary_{memory_day}.txt"
    if load_matching_approval(root, memory_day, diary) is None:
        return None
    work = Path(work_root).resolve() if work_root else root / "recent_diary_worker"
    result_path = work / "worker_results" / memory_day / f"{uuid.uuid4().hex}.json"
    command = [
        sys.executable,
        "-B",
        "-m",
        "src.open_llm_vtuber.memory.recent_diary_worker",
        "--history-root",
        str(root),
        "--reference-time",
        now.isoformat(),
        "--result-path",
        str(result_path),
    ]
    process = subprocess.Popen(
        command,
        cwd=Path(__file__).resolve().parents[3],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return RecentDiaryWorkerLaunch(process, memory_day, result_path)


def _write_result(path: Path, result: dict[str, str | int | float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Approved recent diary worker")
    parser.add_argument("--history-root", required=True)
    parser.add_argument("--reference-time", required=True)
    parser.add_argument("--result-path", required=True)
    arguments = parser.parse_args(argv)
    started = time.monotonic()
    result = {
        "status": "started",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        now = datetime.fromisoformat(arguments.reference_time)
        result["memory_day"] = _memory_day(now)
        _write_result(Path(arguments.result_path), result)
        result = run_recent_diary_worker(arguments.history_root, now)
    except Exception as exc:
        result = {
            **result,
            "status": "failed",
            "error_type": type(exc).__name__,
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "duration_seconds": round(time.monotonic() - started, 3),
        }
        add_failure_details("diary", result, exc)
    try:
        _write_result(Path(arguments.result_path), result)
    except Exception as exc:
        print(f"recent_diary_worker: {type(exc).__name__}", file=sys.stderr)
        return 1
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
