"""One lock protects naming and undo across both server processes."""

from __future__ import annotations

import json
import os
from pathlib import Path

from loguru import logger


def read_ledger(root: Path) -> list[dict]:
    path = Path(root) / ".naming" / "ledger.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    # A damaged line is an error, never permission to rename a previously handled file.
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def append_record(root: Path, record: dict) -> None:
    path = Path(root) / ".naming" / "ledger.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_day_activity(root: Path) -> list[dict]:
    path = Path(root) / ".naming" / "day_activity.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    records = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not an object")
            records.append(row)
        except ValueError:
            logger.warning("[相册起名] 跳过损坏的活动记录行")
    return records


def append_day_activity(root: Path, record: dict) -> None:
    path = Path(root) / ".naming" / "day_activity.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class WorkerLock:
    """Nonblocking byte lock. Call only in write mode, never in dry-run."""

    def __init__(self, root: Path):
        self.path = Path(root) / ".naming" / "worker.lock"
        self.stream = None
        self.acquired = False

    def __enter__(self):
        if os.name != "nt":
            return False
        import msvcrt

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.stream.write(b"\0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.stream.close()
            self.stream = None
            return False
        self.acquired = True
        return True

    def __exit__(self, *_):
        if self.stream is not None:
            import msvcrt

            try:
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self.stream.close()
                self.stream = None
                self.acquired = False
