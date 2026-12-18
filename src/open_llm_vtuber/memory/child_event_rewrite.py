"""Explicit, resumable replacement of daily events, using shared v24 preparation."""

import argparse
import json
from datetime import datetime, time
from pathlib import Path
import uuid

from ..reply_language import reply_language_from_conf
from . import daily_child_events as daily
from .child_event_trial import RATES, TrialStop
from .child_event_v24 import stage_v24, writer_settings
from .child_event_v25 import stage_v25
from .daily_child_event_providers import (
    generate_with_provider,
    default_daily_child_event_settings,
)


class RewriteLedger:
    def __init__(self, path, limit):
        self.path, self.limit = path, limit
        self.data = (
            json.loads(path.read_text(encoding="utf8"))
            if path.exists()
            else {"calls": [], "total_cny": 0, "rates_per_million": RATES}
        )
        if any(x["status"] == "pending" for x in self.data["calls"]):
            raise TrialStop("pending_request_requires_review")

    def call(self, day, system, task, run_dir, settings, schema):
        remote = settings.llm_provider == "deepseek_llm"
        reserve = (
            (
                (
                    (len((system + task).encode("utf8")) + 4096) * RATES["miss"]
                    + settings.max_output_tokens * RATES["output"]
                )
                / 1e6
            )
            if remote
            else 0
        )
        if self.data["total_cny"] + reserve > self.limit:
            raise TrialStop("budget_reservation_exceeds_limit")
        row = {
            "day": day,
            "run": str(run_dir),
            "status": "pending",
            "reserved_cny": reserve,
        }
        self.data["calls"].append(row)
        daily._write_json(self.path, self.data)
        try:
            result = generate_with_provider(
                day, system, task, run_dir, settings, schema
            )
        except Exception:
            # No certain usage receipt: conservatively charge the full reservation.
            row.update(status="conservative_reserved", cost_cny=reserve)
            self.data["total_cny"] += reserve
            daily._write_json(self.path, self.data)
            raise
        response = run_dir / "response.json"
        usage = (
            json.loads(response.read_text(encoding="utf8")).get("usage")
            if remote and response.exists()
            else None
        )
        if remote and (
            not usage
            or "prompt_tokens" not in usage
            or "completion_tokens" not in usage
        ):
            raise TrialStop("usage_missing_requires_review")
        cost = 0
        if usage:
            hit = usage.get("prompt_cache_hit_tokens", 0)
            miss = usage.get("prompt_cache_miss_tokens", usage["prompt_tokens"] - hit)
            cost = (
                hit * RATES["hit"]
                + miss * RATES["miss"]
                + usage["completion_tokens"] * RATES["output"]
            ) / 1e6
        if cost > reserve:
            raise TrialStop("usage_exceeds_reservation_requires_review")
        row.update(status="complete", usage=usage, cost_cny=cost)
        self.data["total_cny"] += cost
        daily._write_json(self.path, self.data)
        return result


def rewrite(
    days,
    history,
    work,
    skip,
    settings,
    replaced,
    *,
    generator=None,
    caller=None,
    lock_root=None,
    enforce_time=False,
    prompt_version="v24",
    language=None,
):
    # Only v24 (default, unchanged) and v25 can be written by this tool.
    stage = {"v24": stage_v24, "v25": stage_v25}[prompt_version]
    locale = {"language": language} if language is not None else {}
    history, work, replaced = (
        Path(history).resolve(),
        Path(work).resolve(),
        Path(replaced).resolve(),
    )
    root = history / "events/child_events"
    if replaced.drive != root.drive or replaced.is_relative_to(history):
        raise ValueError("replacement_archive_must_be_outside_history_on_same_drive")
    replaced.mkdir(parents=True, exist_ok=True)
    errors = 0
    results = []
    for day in sorted(days):
        target = root / day
        if day in skip:
            results.append({"day": day, "status": "skip_protected"})
            continue
        manifest = daily._read_publication_manifest(target)
        if (
            manifest
            and manifest.get("prompt_version") == prompt_version
            and daily.daily_child_event_publication_status(day, history) == "current"
        ):
            # A v25 day with 0 events is "current" too, so it is not written again.
            results.append({"day": day, "status": f"already_{prompt_version}"})
            continue
        if enforce_time and time(9, 30) <= datetime.now().time() < time(12, 30):
            raise TrialStop("daily_update_time_boundary")
        with daily._daily_lock(lock_root or daily.default_work_root(), day):
            before = {
                str(p.relative_to(target)): daily.sha256_file(p)
                for p in target.rglob("*")
                if p.is_file()
            }
            run = work / "runs" / day / uuid.uuid4().hex
            staging = root / ".child_event_staging" / f"{day}_{uuid.uuid4().hex}"
            staging.mkdir(parents=True)
            old = replaced / day
            failed = work / "failed" / f"{day}_{uuid.uuid4().hex}"
            moved = False
            try:
                stage(day, history, staging, run, settings, generator, caller, **locale)
                after = {
                    str(p.relative_to(target)): daily.sha256_file(p)
                    for p in target.rglob("*")
                    if p.is_file()
                }
                if before != after:
                    daily._append_log(work / "run.log", f"SKIP concurrent_edit {day}")
                    results.append({"day": day, "status": "skip_concurrent_edit"})
                    continue
                if old.exists():
                    raise TrialStop("archive_exists_requires_review")
                target.rename(old)
                moved = True
                staging.rename(target)
                if (
                    daily.daily_child_event_publication_status(day, history)
                    != "current"
                ):
                    raise daily.ValidationError("post_replace_not_current")
                results.append({"day": day, "status": "published"})
                daily._append_log(work / "run.log", f"PUBLISHED {day}")
                print(day, "PUBLISHED", flush=True)
            except Exception as exc:
                if moved:
                    if target.exists():
                        failed.parent.mkdir(parents=True, exist_ok=True)
                        target.rename(failed)
                    old.rename(target)
                daily._append_log(
                    work / "run.log", f"FAILED {day} {type(exc).__name__}"
                )
                if isinstance(exc, TrialStop):
                    raise
                errors += 1
                results.append(
                    {"day": day, "status": "failed", "error": type(exc).__name__}
                )
                if errors > 5:
                    raise TrialStop("more_than_5_failed_days") from exc
            finally:
                daily._write_json(work / "results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--skip", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--replaced", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("conf.yaml"))
    parser.add_argument("--budget", type=float, default=5)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--prompt-version", choices=["v24", "v25"], default="v24")
    parser.add_argument("--writer-order", choices=["local", "deepseek_first"])
    args = parser.parse_args()
    # Without --writer-order: v24 keeps its DeepSeek-first writer, v25 uses the local
    # model. Both prompt versions honor a configured events model first.
    writer_order = args.writer_order or (
        "local" if args.prompt_version == "v25" else "deepseek_first"
    )
    settings = default_daily_child_event_settings().model_copy(
        update={"prompt_version": args.prompt_version, "writer_order": writer_order}
    )
    settings = writer_settings(settings, args.config)
    ledger = RewriteLedger(args.work / "cost.json", args.budget)
    days = [
        p.name
        for p in (args.history / "events/child_events").iterdir()
        if p.is_dir() and args.start <= p.name <= args.end
    ]
    rewrite(
        days,
        args.history,
        args.work,
        json.loads(args.skip.read_text(encoding="utf8")),
        settings,
        args.replaced,
        caller=ledger.call,
        enforce_time=args.formal,
        prompt_version=args.prompt_version,
        language=reply_language_from_conf(args.config),
    )


if __name__ == "__main__":
    main()
