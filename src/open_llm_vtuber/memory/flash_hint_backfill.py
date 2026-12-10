"""Find published event cards that still need flash hints, without writing data."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from loguru import logger

from . import daily_child_events as daily
from .flash_hint_store import HINT_FILE, read_day_hints

_DAY_NAME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_CARD_NAME = re.compile(r'[^/\\:*?"<>|\x00-\x1f]+\.txt')
_DEVICE_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", re.I)
_MISDECODED_UTF8 = re.compile(rb"[\xe3-\xe9][\x80-\xbf]{2}")
_KNOWN_MOJIBAKE = daily.MOJIBAKE_EVENT_DIRECTORY_NAME.removesuffix("TXT")


@dataclass(frozen=True)
class BackfillCard:
    day: date
    name: str
    sha256: str


@dataclass(frozen=True)
class BackfillScan:
    cards: tuple[BackfillCard, ...]
    unreadable: int
    blocked: int


def backfill_failure_path(work: Path, day_path: Path) -> Path:
    root_digest = hashlib.sha256(str(day_path.parent.resolve()).encode("utf-8")).hexdigest()
    return work / "flash_hints" / "backfill_attempts" / root_digest / f"{day_path.name}.json"


def backfill_attempts(
    entries: Mapping[str, object], filename: str, sha256: str, model: str, base_url: str,
) -> int:
    entry = entries.get(filename)
    if not isinstance(entry, dict) or (
        entry.get("sha256"), entry.get("model"), entry.get("endpoint_sha256")
    ) != (sha256, model, endpoint_fingerprint(base_url)):
        return 0
    attempts = entry.get("attempts")
    return attempts if type(attempts) is int and attempts >= 0 else 0


def endpoint_fingerprint(base_url: str) -> str:
    return hashlib.sha256(base_url.encode("utf-8")).hexdigest()


def _read_failures(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _has_mojibake(text: str) -> bool:
    if "\ufffd" in text or _KNOWN_MOJIBAKE in text:
        return True
    # UTF-8 Chinese text saved after decoding as Windows-1252 or Latin-1.
    # Use complete multibyte sequences instead of matching isolated accents.
    return any(
        _MISDECODED_UTF8.search(text.encode(encoding, errors="replace"))
        for encoding in ("cp1252", "latin-1")
    )


def _safe_name(name: str) -> bool:
    return (
        _CARD_NAME.fullmatch(name) is not None
        and not _DEVICE_NAME.fullmatch(name.split(".", 1)[0].rstrip())
        and not _has_mojibake(name)
    )


def read_backfill_card(path: Path) -> bytes:
    """Read a card without following links out of the published folder."""
    if not _safe_name(path.name) or path.is_symlink() or path.resolve() != path:
        raise ValueError("unsafe_event_filename")
    return path.read_bytes()


def validate_backfill_card(raw: bytes) -> None:
    if _has_mojibake(raw.decode("utf-8-sig")):
        raise ValueError("unreadable_event_text")


def _published_names(day_path: Path) -> tuple[tuple[str, ...], bool]:
    manifest_path = day_path / daily.MANIFEST_FILENAME
    manifest = None if manifest_path.is_symlink() else daily._read_publication_manifest(day_path)
    if manifest is None:
        return (), True
    status = manifest.get("status")
    if not isinstance(status, str) or not status:
        return (), True
    if status != "published":
        return (), False
    files = manifest.get("event_files")
    if not isinstance(files, list):
        return (), True
    names = set()
    bad_entry = False
    for entry in files:
        name = entry.get("name") if isinstance(entry, dict) else None
        if isinstance(name, str) and name:
            names.add(name)
        else:
            bad_entry = True
    return tuple(sorted(names)), bad_entry


def _scan_day(
    day_path: Path, day: date, work: Path, model: str, base_url: str,
) -> tuple[BackfillScan, bool]:
    empty = BackfillScan((), 0, 0)
    if day_path.is_symlink() or day_path.resolve() != day_path:
        return empty, True
    names, bad_entry = _published_names(day_path)
    if not names:
        return empty, bad_entry
    cards_dir = day_path / daily.EVENT_DIRECTORY_NAME
    if (
        not cards_dir.is_dir()
        or cards_dir.is_symlink()
        or cards_dir.resolve() != cards_dir
        or (day_path / HINT_FILE).is_symlink()
    ):
        return empty, True

    hints = read_day_hints(day_path)
    failures = _read_failures(backfill_failure_path(work, day_path))
    cards = []
    unreadable = blocked = 0
    for name in names:
        hint = hints.get(name)
        try:
            if not _safe_name(name):
                raise ValueError("unsafe_event_filename")
            path = cards_dir / name
            if not path.is_symlink() and not path.is_file():
                continue
            raw = read_backfill_card(path)
        except (OSError, ValueError):
            unreadable += hint is None
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if hint is not None and hint.sha256 == digest:
            continue
        try:
            validate_backfill_card(raw)
        except ValueError:
            unreadable += 1
            continue
        if backfill_attempts(failures, name, digest, model, base_url) >= 3:
            blocked += 1
            continue
        cards.append(BackfillCard(day, name, digest))
    return BackfillScan(tuple(cards), unreadable, blocked), bad_entry


def scan_backfill(
    events_root: Path, work: Path, model: str, base_url: str = "",
    *, skip_days: Collection[date] = (),
) -> BackfillScan:
    """Scan newest first and exclude days reserved for nightly work."""
    try:
        root = events_root.resolve()
        day_paths = sorted(root.iterdir(), reverse=True)
    except FileNotFoundError:
        return BackfillScan((), 0, 0)
    except OSError:
        logger.warning("[旧卡补提起说法] 无法读取事件目录，本次先跳过。")
        return BackfillScan((), 0, 0)

    cards = []
    unreadable = blocked = bad_days = 0
    skipped = set(skip_days)
    for day_path in day_paths:
        if day_path.name == ".child_event_staging":
            continue
        try:
            if not day_path.is_dir() and not day_path.is_symlink():
                continue
            if not _DAY_NAME.fullmatch(day_path.name):
                bad_days += 1
                continue
            day = date.fromisoformat(day_path.name)
        except (OSError, ValueError):
            bad_days += 1
            continue
        if day in skipped:
            continue
        try:
            scan, bad_day = _scan_day(day_path, day, work, model, base_url)
        except OSError:
            bad_days += 1
            continue
        bad_days += bad_day
        cards.extend(scan.cards)
        unreadable += scan.unreadable
        blocked += scan.blocked
    if bad_days:
        logger.warning("[旧卡补提起说法] 跳过了 {} 个目录或清单问题。", bad_days)
    return BackfillScan(tuple(cards), unreadable, blocked)
