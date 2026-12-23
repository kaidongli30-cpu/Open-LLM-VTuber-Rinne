"""Is the private QQ account actually logged in right now?

The silent remote probe's last result in the transport-health file decides: it
must have succeeded recently, with nothing failing since.  When the supervisor
script is running, its fresh status file must also say ``ready``; without the
supervisor, a missing or old status file is passed over.  Anything else that is
missing, malformed or erroring counts as offline.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re

STATUS_MAX_AGE = timedelta(seconds=90)
PROBE_MAX_AGE = timedelta(minutes=3)
_MAX_FILE_BYTES = 64 * 1024


def _parse_time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    # .NET writes seven fractional digits; Python accepts six.
    text = re.sub(r"(\.\d{6})\d+(?=[+-]\d{2}:\d{2}$)", r"\1", text)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None


def _load(path: Path) -> dict:
    if path.is_symlink() or path.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError("unusable_file")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("unusable_file")
    return payload


def offline_reason(root: Path | str, now: datetime | None = None) -> str:
    """Return "" when QQ looks logged in, otherwise a short machine reason."""
    try:
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        runtime = Path(root) / "runtime"
        try:
            status = _load(runtime / "status.json")
        except FileNotFoundError:
            status = {}
        updated = _parse_time(status.get("updated_at"))
        supervised = (updated is not None
                      and -timedelta(seconds=30) <= now - updated <= STATUS_MAX_AGE)
        if supervised and status.get("state") != "ready":
            return "status_not_ready"
        health = _load(runtime / "transport_health.json")
        ok_at = _parse_time(health.get("last_probe_ok_at"))
        if ok_at is None or now - ok_at > PROBE_MAX_AGE:
            return "probe_stale"
        failed_at = _parse_time(health.get("last_probe_failed_at"))
        failures = health.get("consecutive_probe_failures", 0)
        if (type(failures) is not int or failures != 0
                or (failed_at is not None and failed_at > ok_at)):
            return "probe_failed"
        return ""
    except Exception:
        return "check_error"


def qq_online(root: Path | str, now: datetime | None = None) -> bool:
    return offline_reason(root, now) == ""
