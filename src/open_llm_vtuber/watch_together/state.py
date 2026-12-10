"""The file that remembers whether "陪看" is ticked.

``state.json`` (in ``chat_history/<conf_uid>/watch_together``): the pet's
right-click item writes it through the backend (the control tool can too),
and the service reads it every second.

Every write goes to a temporary file first and then replaces the target.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

STATE_VERSION = 1
STATE_FILE_NAME = "state.json"
WATCH_DIR_NAME = "watch_together"


def watch_root(history_dir: str | Path) -> Path:
    return Path(history_dir) / WATCH_DIR_NAME


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json_atomic(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(temporary, path)


def read_watching(path: str | Path) -> bool:
    """False when the file is missing, unreadable or from another version."""

    data = _read_json(Path(path))
    if not data or data.get("version") != STATE_VERSION:
        return False
    return data.get("watching") is True


def write_watching(path: str | Path, watching: bool, now: datetime) -> dict:
    data = dict(
        version=STATE_VERSION,
        watching=bool(watching),
        changed_at=now.isoformat(timespec="seconds"),
    )
    write_json_atomic(path, data)
    return data
