"""Run one old-card hint through the same guarded writer used at night."""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import date
from pathlib import Path

from upgrade_codes.upgrade_core.language import get_system_language

from . import daily_child_events as daily
from .child_event_activity import activity_path
from .child_event_v24 import writer_settings
from .daily_child_event_providers import DEADLINE_ERROR, DailyChildEventProviderError
from .flash_hint_backfill import (
    _read_failures,
    backfill_attempts,
    backfill_failure_path,
    endpoint_fingerprint,
    read_backfill_card,
    validate_backfill_card,
)
from .flash_hint_generation import (
    _card_source,
    _digest,
    _save_entries,
    hint_publication,
    hint_writer,
    parse_hint,
    published_cards,
)
from .flash_hint_store import HINT_FILE, read_day_hints

ONLINE_QUIET_SECONDS = 120
ONLINE_BOOT_LIMIT = 100
LOCAL_BOOT_LIMIT = 30


def recent_input(activity: Path, seconds: float, *, since: float = 0) -> bool:
    try:
        since = max(since, activity.stat().st_mtime)
    except FileNotFoundError:
        pass
    except OSError:
        return True
    return time.time() - since < seconds


def request_marker(result_path: Path) -> Path:
    return result_path.with_suffix(".requested")


def ownership_marker(work: Path, day_path: Path) -> Path:
    return backfill_failure_path(work, day_path).with_suffix(".backfill-origin")


def _provider_failure(exc: DailyChildEventProviderError) -> str:
    code = str(exc)
    if code == "api_key_missing":
        return "missing_key"
    if code in {
        f"provider_http_error:{status}" for status in (401, 402, 403)
    }:
        return "access"
    if code.startswith((
        "provider_connection_error:", "provider_http_error:5", "ollama_stream_error:",
    )) or code in {
        "provider_http_error:408", "provider_http_error:429", "ollama_stream_incomplete",
        DEADLINE_ERROR,
    }:
        return "network"
    return "card_failure"


def run_backfill_card(day, name, history, work, settings, config_path, gate, result_path, *, online):
    """Check the latest source under its day lock and commit at most one hint."""
    selected = writer_settings(settings, config_path)
    outcome = {"memory_day": day, "job": "flash_hint_backfill"}
    if not settings.enabled or (selected.llm_provider != "ollama_llm") != online:
        return outcome | {"status": "route_changed"}

    day = date.fromisoformat(day).isoformat()
    events = history / "events" / "child_events"
    day_path = events / day
    if day_path.resolve() != events.resolve() / day or (
        day_path / daily.MANIFEST_FILENAME
    ).is_symlink():
        return outcome | {"status": "unreadable"}
    staging = daily.worker_staging_path(events, day, gate)
    failure_path = backfill_failure_path(work, day_path)
    activity = activity_path(history)
    quiet_seconds = ONLINE_QUIET_SECONDS if online else settings.wait_for_idle_minutes * 60

    with hint_publication(day_path, work, staging):
        if (day_path / HINT_FILE).is_symlink():
            return outcome | {"status": "unreadable"}
        entries = read_day_hints(day_path)
        existing = entries.get(name)
        path = next((path for path in published_cards(day_path) if path.name == name), None)
        if path is None:
            return outcome | {"status": "existing" if existing is not None else "unreadable"}
        try:
            raw = read_backfill_card(path)
        except (OSError, ValueError):
            return outcome | {"status": "existing" if existing is not None else "unreadable"}
        digest = _digest(raw)
        if existing is not None and existing.sha256 == digest:
            return outcome | {"status": "existing"}
        try:
            validate_backfill_card(raw)
            source = _card_source(raw)
        except ValueError:
            return outcome | {"status": "unreadable"}
        failures = _read_failures(failure_path)
        attempts = backfill_attempts(failures, name, digest, selected.model, selected.base_url)
        if attempts >= 3:
            return outcome | {"status": "blocked"}

        with hint_writer(settings, config_path, work) as generate:
            if daily.cancellation_claimed(gate) or recent_input(activity, quiet_seconds):
                return outcome | {"status": "waiting"}
            request_marker(result_path).touch()
            try:
                response = generate(day, source, work / "flash_hints" / day / result_path.stem, False)
                hint = parse_hint(response.text, raw)
                status = "written"
            except DailyChildEventProviderError as exc:
                status = _provider_failure(exc)
            except ValueError:
                status = "card_failure"

        if status == "missing_key":
            request_marker(result_path).unlink(missing_ok=True)
        if status not in {"card_failure", "written"}:
            return outcome | {"status": status}
        try:
            unchanged = not path.is_symlink() and path.read_bytes() == raw
        except OSError:
            return outcome | {"status": "unreadable"}
        if not unchanged:
            return outcome | {"status": "retry"}
        if not daily.claim_publication_gate(gate):
            return outcome | {"status": "interrupted"}
        if status == "card_failure":
            failures[name] = {
                "sha256": digest, "model": selected.model,
                "endpoint_sha256": endpoint_fingerprint(selected.base_url),
                "attempts": attempts + 1,
            }
            daily._write_json(failure_path, failures)
            return outcome | {"status": "blocked" if attempts + 1 >= 3 else "retry"}

        if not (day_path / HINT_FILE).exists():
            marker = ownership_marker(work, day_path)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        entries[name] = hint
        _save_entries(day_path, staging, entries)
        if name in failures:
            del failures[name]
            daily._write_json(failure_path, failures)
        return outcome | {"status": status}


def read_backfill_result(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    status = data.get("status") if isinstance(data, dict) else None
    if not isinstance(status, str):
        raise ValueError("invalid backfill worker result")
    return status


class BackfillBatch:
    """The per-start allowance and progress, owned by the backend process."""

    def __init__(self, scan, online: bool):
        self.cards = deque(scan.cards)
        self.had_cards = bool(self.cards)
        self.unreadable = scan.unreadable
        self.blocked = scan.blocked
        self.limit = ONLINE_BOOT_LIMIT if online else LOCAL_BOOT_LIMIT
        self.online = online
        self.requested = 0
        self.written = 0
        self.retry = 0
        self.failure_streak = 0
        self.network_streak = 0
        self.stop_reason = ""

    @property
    def runnable(self) -> bool:
        return bool(self.cards) and not self.stop_reason and self.requested < self.limit

    def finish(self, status: str, *, requested: bool) -> None:
        self.requested += int(requested)
        if status in {"waiting", "interrupted"}:
            return
        self.cards.popleft()
        if status == "written":
            self.written += 1
            self.failure_streak = self.network_streak = 0
        elif status == "unreadable":
            self.unreadable += 1
        elif status == "blocked":
            self.blocked += 1
        elif status != "existing":
            self.retry += 1
        if requested and status in {"network", "retry", "blocked"}:
            self.failure_streak += 1
            self.network_streak = self.network_streak + 1 if status == "network" else 0
        if status == "missing_key":
            self.stop_reason = (
                "没有能用的钥匙，这次没有发出请求，先停下。"
                if get_system_language() == "zh"
                else "No usable key, so nothing was sent. Stopped for now."
            )
        elif status == "access":
            self.stop_reason = "接口拒绝了请求（钥匙或余额的问题），这次先停下。"
        elif self.network_streak >= 3:
            self.stop_reason = "连不上接口（网络或代理的问题），这次先停下。"
        elif self.failure_streak >= 3:
            self.stop_reason = (
                "接口连续几次没写成，可以检查模型名或接口地址。"
                "这次先停下，下次开机再试。"
            )
        elif status in {"route_changed", "disabled"}:
            self.stop_reason = "每日事件设置变了，下次开机按新设置继续。"

    def progress(self, *, waiting: bool = False) -> str:
        if not self.had_cards:
            return ""
        remaining = len(self.cards) + self.retry + self.blocked
        if not remaining and not self.unreadable:
            return f"全部补完了（这次补了 {self.written} 张）。" if self.written else ""
        text = f"这次补了 {self.written} 张"
        if remaining:
            text += f"，还差 {remaining} 张"
        parts = [text + "。"]
        if self.blocked:
            parts.append(f"有 {self.blocked} 张待处理。")
        if self.unreadable:
            parts.append(f"有 {self.unreadable} 张读不出，已跳过。")
        if self.stop_reason:
            parts.append(self.stop_reason)
        elif self.requested >= self.limit and self.cards:
            parts.append("下次开机接着补。")
        elif self.retry:
            parts.append(f"有 {self.retry} 张没写成，下次开机再试。")
        if self.runnable and waiting:
            parts.append(
                "等两分钟没有新的聊天后再补。" if self.online
                else "用的是本机模型，等你一段时间不用电脑时再补。"
            )
        return "".join(parts)
