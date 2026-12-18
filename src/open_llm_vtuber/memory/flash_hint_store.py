"""Read optional, versioned mention hints without loading a model or writer."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..reply_language import normalize_reply_language, prose_validation_limit

HINT_FILE = "提起说法.json"
HINT_VERSION = 1
SUMMARY_MAX_CHARS = 60
_SHA256 = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class FlashHint:
    sha256: str
    summary: str | None
    mentions: tuple[str, ...]
    language: str = "zh"


def short_line(value: object, limit: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and value == value.strip()
        and value.splitlines() == [value]
    )


def read_day_hints(day_path: Path, *, language="zh") -> dict[str, FlashHint]:
    try:
        payload = json.loads((day_path / HINT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("version") != HINT_VERSION:
        return {}
    cards = payload.get("cards")
    if not isinstance(cards, dict):
        return {}
    entries = {}
    for filename, entry in cards.items():
        if not isinstance(entry, dict) or not filename.endswith(".txt"):
            continue
        digest, summary, mentions = (
            entry.get("sha256"),
            entry.get("summary"),
            entry.get("mentions"),
        )
        row_language = normalize_reply_language(entry.get("language", language))
        if (
            "/" not in filename
            and "\\" not in filename
            and isinstance(digest, str)
            and _SHA256.fullmatch(digest)
            and (summary is None or short_line(summary, prose_validation_limit(SUMMARY_MAX_CHARS, row_language)))
            and isinstance(mentions, list)
            and 3 <= len(mentions) <= 6
            and all(short_line(mention, prose_validation_limit(24, row_language)) for mention in mentions)
            and len(set(mentions)) == len(mentions)
        ):
            entries[filename] = FlashHint(digest, summary, tuple(mentions), row_language)
    return entries


def validated_hint(entries: Mapping[str, FlashHint], path: Path) -> FlashHint | None:
    entry = entries.get(path.name)
    if entry is None:
        return None
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    return entry if digest == entry.sha256 else None
