"""Check idle, compare the local writer's modes, or backfill selected days."""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from ctypes import wintypes
from datetime import date, datetime, time as clock_time, timedelta
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.open_llm_vtuber.memory.child_event_activity import activity_path  # noqa: E402
from src.open_llm_vtuber.memory.daily_child_event_providers import (  # noqa: E402
    _open_ollama,
    _try_unload_ollama,
    load_daily_child_event_settings,
    local_ollama_only,
)
from src.open_llm_vtuber.memory.flash_hint_generation import (  # noqa: E402
    hint_writer,
    process_hint_day,
    published_cards,
    staging_has_work,
)
from src.open_llm_vtuber.memory.idle_child_events import (  # noqa: E402
    BUSY_GPU_RECHECK_SECONDS,
    GPU_SAMPLE_WINDOW_SECONDS,
    GpuIdleCheck,
)
from src.open_llm_vtuber.watch_together.state import (  # noqa: E402
    STATE_FILE_NAME,
    read_watching,
    watch_root,
)
from tools.flash_hint_deepseek import run_deepseek_backfill  # noqa: E402

SAMPLE_MODEL = "qwen3.8:27B"
MIN_IDLE_SECONDS = 20 * 60
MIN_KEYBOARD_IDLE_SECONDS = 20 * 60
WAIT_INTERVAL = timedelta(minutes=5)
DEADLINE_REASON = "Wait deadline reached."


def _local_settings(settings):
    url = urllib.parse.urlsplit(settings.base_url)
    if not (
        settings.enabled
        and settings.llm_provider == "ollama_llm"
        and settings.model == SAMPLE_MODEL
        and not settings.proxy_url
        and url.scheme == "http"
        and url.hostname in {"localhost", "127.0.0.1", "::1"}
        and not (url.username or url.password or url.query or url.fragment)
        and url.path.rstrip("/") in {"", "/v1", "/api"}
    ):
        raise ValueError(
            f"Expected the configured loopback Ollama {SAMPLE_MODEL} writer."
        )
    host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
    base = f"http://{host}:{url.port or 11434}"
    return settings.model_copy(
        update={
            "base_url": base,
            "timeout_seconds": settings.local_timeout_seconds
            or settings.timeout_seconds,
        }
    )


def _windows_input() -> tuple[int, float]:
    class LastInput(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    info = LastInput(ctypes.sizeof(LastInput), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        raise OSError("Windows idle status unavailable")
    elapsed = (ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF
    return info.dwTime, elapsed / 1000


class BackfillIdleCheck:
    def __init__(self, live_history: Path, base_url: str, deadline: datetime | None = None):
        self.live_history = live_history
        self.base_url = base_url
        self.deadline = deadline
        self.input_at_start, idle_seconds = _windows_input()
        self.next_process_check = 0.0
        self.reason = (
            f"Windows keyboard/mouse activity in the last {MIN_KEYBOARD_IDLE_SECONDS // 60} minutes."
            if idle_seconds < MIN_KEYBOARD_IDLE_SECONDS
            else ""
        )

    def _user_check(self) -> str:
        try:
            last_chat = activity_path(self.live_history).stat().st_mtime
            watch = watch_root(self.live_history) / STATE_FILE_NAME
            if time.time() - last_chat < MIN_IDLE_SECONDS:
                return "Desktop/QQ conversation in the last 20 minutes."
            if read_watching(watch):
                return "Watch-together is active."
            if _windows_input()[0] != self.input_at_start:
                return "New Windows keyboard or mouse activity."
            if staging_has_work(self.live_history / "events" / "child_events"):
                return "Daily card staging has work."
            now = time.monotonic()
            if now >= self.next_process_check:
                self.next_process_check = now + 5
                active = subprocess.run(
                    ["tasklist", "/FO", "CSV", "/NH"],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    check=True,
                    timeout=3,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).stdout.casefold()
                if "dyinglightgame" in active or "dyinglight2" in active:
                    return "A Dying Light game is running."
        except (OSError, ValueError, subprocess.SubprocessError):
            return "Cannot verify live activity or game status."
        return ""

    def should_stop(self) -> bool:
        if self.deadline is not None and datetime.now() >= self.deadline:
            self.reason = DEADLINE_REASON
        elif not self.reason:
            self.reason = self._user_check()
        return bool(self.reason)

    def verify_start(self) -> None:
        gpu = GpuIdleCheck()
        for offset in range(0, GPU_SAMPLE_WINDOW_SECONDS + 1, BUSY_GPU_RECHECK_SECONDS):
            if self.should_stop():
                raise ValueError(self.reason)
            now = time.monotonic()
            ready = gpu.sample(now)
            if offset < GPU_SAMPLE_WINDOW_SECONDS:
                delay = BUSY_GPU_RECHECK_SECONDS
                if self.deadline is not None:
                    delay = min(delay, (self.deadline - datetime.now()).total_seconds())
                time.sleep(max(0, delay))
        if self.should_stop():
            raise ValueError(self.reason)
        if not (gpu.samples and gpu.samples[-1][0] == now and gpu.samples[-1][1]):
            raise ValueError("No usable GPU reading at the end of the sample window.")
        if not ready:
            raise ValueError("GPU is busy or the one-minute GPU sample window is incomplete.")
        request = urllib.request.Request(f"{self.base_url}/api/ps")
        with _open_ollama(request, timeout=3) as response:
            running = json.load(response)["models"]
        if not isinstance(running, list):
            raise ValueError("Cannot verify Ollama activity.")
        if any(
            item.get("model", item.get("name", "")).casefold()
            == SAMPLE_MODEL.casefold()
            for item in running
        ):
            raise ValueError("The event writer is already loaded in Ollama.")
        if self.should_stop():
            raise ValueError(self.reason)


def _wait_clock(value):
    try:
        parsed = datetime.strptime(value, "%H:%M").time()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a local 24-hour time, e.g. 09:00.") from exc
    return parsed


def _next_deadline(now: datetime, clock: clock_time) -> datetime:
    target = datetime.combine(now.date(), clock)
    return target if target >= now else target + timedelta(days=1)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check-idle", "sample", "backfill", "backfill-deepseek"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--activity-root", type=Path, help="Live history, read only"
    )
    parser.add_argument(
        "--history-root", type=Path, help="Separate writable history snapshot"
    )
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--days", nargs="+", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, help="JSONL results, appended per card")
    parser.add_argument("--wait-until", type=_wait_clock, metavar="HH:MM",
                        help="Check every five minutes until the next local time")
    parser.add_argument("--all", action="store_true", help="All published dates for DeepSeek")
    parser.add_argument("--run", action="store_true", help="Send paid DeepSeek requests")
    parser.add_argument("--max-calls", type=int, help="Hard request limit for DeepSeek")
    parser.add_argument(
        "--redo-missing-summary", action="store_true",
        help="Also regenerate saved hints whose summary is missing",
    )
    args = parser.parse_args(argv)
    if args.mode == "backfill-deepseek":
        if not all((args.history_root, args.work_root, args.output)):
            parser.error("backfill-deepseek requires --history-root, --work-root and --output")
        if args.all == bool(args.days):
            parser.error("backfill-deepseek requires exactly one of --all and --days")
        if args.max_calls is None or args.max_calls < 1:
            parser.error("backfill-deepseek requires a positive --max-calls")
        if args.wait_until is not None:
            parser.error("--wait-until requires sample mode")
        return args
    if args.run or args.all or args.max_calls is not None or args.redo_missing_summary:
        parser.error(
            "--run, --all, --max-calls and --redo-missing-summary require backfill-deepseek"
        )
    if args.activity_root is None:
        parser.error("--activity-root is required for local modes")
    if args.mode != "check-idle" and not all(
        (args.history_root, args.work_root, args.days, args.output)
    ):
        parser.error(
            "sample and backfill require --history-root, --work-root, --days and --output"
        )
    if args.mode == "sample" and len(set(args.days)) != 3:
        parser.error("sample requires exactly three distinct days")
    if args.wait_until is not None and args.mode != "sample":
        parser.error("--wait-until requires sample mode")
    return args


def _trial(args, settings, should_stop, job_id):
    live = args.activity_root.resolve(strict=True)
    history = args.history_root.resolve(strict=True)
    work = args.work_root.resolve()
    output_path = args.output.resolve()
    paths = (history, work, output_path, (work / "flash_hints").resolve())
    if any(path.is_relative_to(live) or live.is_relative_to(path) for path in paths):
        raise ValueError(
            "Use a separate snapshot and output paths outside live history."
        )
    if any(path.drive.casefold() != "g:" for path in paths):
        raise ValueError(
            "The local trial requires the G: snapshot, work and output paths."
        )
    events = history / "events" / "child_events"
    staging = (events / ".child_event_staging").resolve()
    if args.mode == "backfill" and not staging.is_relative_to(history):
        raise ValueError("Backfill staging must be inside the snapshot.")
    days = [events / day.isoformat() for day in sorted(set(args.days))]
    if any(
        not path.resolve().is_relative_to(history) or not published_cards(path)
        for path in days
    ):
        raise ValueError(
            "All selected dates must have published cards in the snapshot."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    modes = (False, True) if args.mode == "sample" else (settings.think,)
    with output_path.open("a", encoding="utf-8", newline="\n") as output:

        def report(item):
            if args.mode == "sample":
                item = {"run_id": job_id, **item}
            line = json.dumps(item, ensure_ascii=False)
            print(line, flush=True)
            output.write(line + "\n")
            output.flush()

        incomplete = False
        with hint_writer(settings, args.config, work, local_only=True) as generate:
            for think in modes:
                for day in days:
                    status = process_hint_day(
                        day,
                        work,
                        generate,
                        think=think,
                        report=report,
                        should_stop=should_stop,
                        sample=args.mode == "sample",
                        staging=None if args.mode == "sample" else staging / f"{day.name}_{job_id}",
                    )
                    report({"day": day.name, "think": think, "day_status": status})
                    if status == "interrupted":
                        return 2
                    incomplete |= status != "complete"
        return int(incomplete)


def _trial_worker(args, settings, stop, status, job_id):
    try:
        with local_ollama_only(stop.is_set):
            status.value = _trial(args, settings, stop.is_set, job_id)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Deferred: {exc}", file=sys.stderr)


def _supervised_trial(args, settings, idle):
    # Watching from the parent also works while Ollama is loading or has sent no chunks.
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    status = context.Value("i", 2)
    job_id = uuid4().hex
    process = context.Process(target=_trial_worker, args=(args, settings, stop, status, job_id))
    process.start()
    try:
        while process.is_alive() and not idle.should_stop():
            process.join(0.5)
        if idle.reason:
            print(f"Deferred: {idle.reason}", file=sys.stderr)
            return 2
        return status.value if process.exitcode == 0 else 2
    finally:
        stop.set()
        process.join(1)
        if process.is_alive():
            process.terminate()
            process.join()
            if not staging_has_work(args.activity_root / "events" / "child_events"):
                _try_unload_ollama(settings)
            if args.mode == "backfill":
                root = args.history_root.resolve()
                staging = (root / "events" / "child_events" / ".child_event_staging").resolve()
                if root.drive.casefold() == "g:" and staging.is_relative_to(root):
                    for day in args.days:
                        target = staging / f"{day.isoformat()}_{job_id}"
                        if target.resolve().parent == staging and target.is_dir():
                            shutil.rmtree(target)
        process.close()


def _wait_for_sample(args, settings, deadline):
    log_path = args.output.resolve().with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message):
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    log(f"WAIT until {deadline.isoformat(timespec='minutes')} local time")
    try:
        while (started := datetime.now()) < deadline:
            idle = BackfillIdleCheck(args.activity_root, settings.base_url, deadline)
            with local_ollama_only(idle.should_stop):
                try:
                    idle.verify_start()
                except (OSError, ValueError, RuntimeError, KeyError, AttributeError,
                        subprocess.SubprocessError) as exc:
                    log(f"CHECK deferred: {exc}")
                else:
                    log("CHECK ready; starting a fresh sample")
                    result = _supervised_trial(args, settings, idle)
                    if result == 2 and idle.reason:
                        log(f"SAMPLE stopped: {idle.reason}")
                    else:
                        log("EXIT sample finished" if result == 0 else f"EXIT sample error ({result})")
                        return result
            next_check = min(started + WAIT_INTERVAL, deadline)
            while (remaining := (next_check - datetime.now()).total_seconds()) > 0:
                time.sleep(min(remaining, 60))
        log(f"EXIT {DEADLINE_REASON}")
        return 0
    except KeyboardInterrupt:
        log("EXIT cancelled by Ctrl+C")
        return 130
    except Exception as exc:
        log(f"EXIT error: {exc}")
        return 2


def main(argv=None):
    args = _parse_args(argv)
    if args.mode == "backfill-deepseek":
        return run_deepseek_backfill(args)
    if os.name != "nt":
        print("Idle monitoring for local trials requires Windows.", file=sys.stderr)
        return 2
    try:
        if not args.config.is_file():
            raise ValueError("Daily writer configuration not found.")
        settings = _local_settings(load_daily_child_event_settings(args.config))
        if args.wait_until is not None:
            if args.output.resolve().with_suffix(".log").resolve().drive.casefold() != "g:":
                raise ValueError("The local trial log must be on G:.")
            return _wait_for_sample(args, settings, _next_deadline(datetime.now(), args.wait_until))
        idle = BackfillIdleCheck(args.activity_root, settings.base_url)
        with local_ollama_only(idle.should_stop):
            idle.verify_start()
            if args.mode == "check-idle":
                print("Idle checks are clear. No generation was requested.")
                return 0
            return _supervised_trial(args, settings, idle)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        AttributeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Deferred: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
