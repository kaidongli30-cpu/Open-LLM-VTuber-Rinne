"""Local-only reads and saves for the desktop "memory" and "library" pages.

The settings window shows one memory day at a time (the diary compaction, the
Layer 2 changes of that day and the day's child events) and the user's file
library. Edits are staged in the client and arrive in one save request. Each
change is checked with the manual-edit validators the memory pipeline already
uses, and every check runs before the first byte is written, so a rejected save
leaves all files as they were.

Replies never echo file contents into logs; only fixed codes are logged.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from . import file_library
from .data_paths import resolve_character_history_root
from .memory import daily_child_events as child_events
from .memory import recent_diary_compaction as compaction
from .memory.child_event_card import (
    LABELS,
    card_field_pattern,
    card_label,
    card_label_prefixes,
    card_type,
    parse_card_type,
)
from .memory.layer2_context import (
    CURRENT_CONTEXT_NAME,
    LAYER2_DIRECTORY_NAME,
    MAX_CURRENT_CONTEXT_BYTES,
)
from .memory.mandatory_response_rules import (
    MANDATORY_RESPONSE_RULES_NAME,
    MAX_MANDATORY_RESPONSE_RULES_BYTES,
    load_mandatory_response_rules,
)
from .reply_language import prose_character_limit
from .settings_api import local_refusal_reason, log_settings_refusal
from .utils.recycle_bin import RecycleBinError, send_to_recycle_bin

REPLY_TYPES = {
    "settings-memory-read": "settings-memory-snapshot",
    "settings-memory-apply": "settings-memory-applied",
    "settings-library-read": "settings-library-snapshot",
    "settings-library-apply": "settings-library-applied",
}
MESSAGE_TYPES = frozenset(REPLY_TYPES)
BACKUP_DIRECTORY_NAME = ".client_edit_backups"
START_MARKER = "<current_user_background>"
END_MARKER = "</current_user_background>"
MAX_MEMORY_DAYS = 60
MAX_OPERATIONS = 500
EVENT_TYPES = ("事件", "瞬间")
MAX_EVENT_TITLE_CHARS = 80
MAX_EVENT_DESCRIPTION_CHARS = 4000
LIBRARY_TOPS = {"image": "images", "video": "videos", "document": "documents"}
# New files land in these folders right under each top (uploads: file_library
# and routes.py; QQ media: agent_runtime/private_media.py), so they keep their
# names.
LIBRARY_INBOXES = ("待整理", "QQ收件箱")
_INBOX_KEYS = {name.casefold() for name in LIBRARY_INBOXES}
MAX_LIBRARY_NAME_CHARS = 120
_DAY = re.compile(r"^20\d{2}-\d{2}-\d{2}$")
_DIARY_NAME = re.compile(r"^diary_(20\d{2}-\d{2}-\d{2})\.txt$")
_EVENT_FIELD_LINE = re.compile(
    r"^(?:" + "|".join(re.escape(prefix) for field in LABELS for prefix in card_label_prefixes(field)) + r")",
    re.MULTILINE,
)
_BAD_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}

RunningJobs = Callable[[], set[tuple[str, str]]]


class ClientFilesError(Exception):
    """A refusal with a fixed code the client translates for the user."""

    def __init__(self, code: str, *, target: str | None = None, **detail: Any):
        super().__init__(code)
        self.code = code
        self.target = target
        self.detail = {key: value for key, value in detail.items() if value is not None}

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, **self.detail}
        if self.target is not None:
            payload["target"] = self.target
        return payload


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _valid_day(value: Any) -> str:
    if not isinstance(value, str) or not _DAY.fullmatch(value):
        raise ClientFilesError("bad_request")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ClientFilesError("bad_request") from None
    return value


def _write_atomic(
    path: Path, data: bytes, *, temp_directory: Path | None = None
) -> None:
    directory = temp_directory or path.parent
    temporary = directory / f".{uuid.uuid4().hex[:12]}.client-edit.tmp"
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


# ---------------------------------------------------------------- Layer 2 text


def _layer2_titles() -> tuple[dict[str, str], set[str]]:
    from .memory.layer2_v2 import BLOCK_TITLES, LEGACY_BLOCK_TITLES

    canonical = {title: title for title in BLOCK_TITLES.values()}
    for number, legacy in LEGACY_BLOCK_TITLES.items():
        canonical[legacy] = BLOCK_TITLES[number]
    return canonical, set(canonical)


def extract_overview(context: str) -> str | None:
    """Return the editable text between the background markers, if present."""

    start = context.find(START_MARKER)
    end = context.rfind(END_MARKER)
    if start < 0 or end <= start:
        return None
    return context[start + len(START_MARKER) : end].strip()


def _overview_blocks(text: str | None) -> list[tuple[str, list[str]]]:
    """Tolerant display parser; strict validation happens only on save."""

    if not text:
        return []
    canonical, _ = _layer2_titles()
    blocks: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("### "):
            title = line[4:].strip()
            title = canonical.get(title, title)
            current = next((block for block in blocks if block[0] == title), None)
            if current is None:
                current = (title, [])
                blocks.append(current)
            continue
        if current is None:
            current = ("", [])
            blocks.append(current)
        if line.startswith("- "):
            current[1].append(line[2:].strip())
        elif current[1]:
            current[1][-1] += " " + line.strip()
        else:
            current[1].append(line.strip())
    return blocks


def diff_overviews(before: str | None, after: str | None) -> list[dict[str, Any]]:
    """Line changes per block, in reading order, like tracked changes."""

    before_blocks = dict(_overview_blocks(before))
    after_blocks = _overview_blocks(after)
    titles = [title for title, _ in after_blocks]
    titles += [title for title in before_blocks if title not in titles]
    after_map = dict(after_blocks)
    result = []
    for title in titles:
        old = (
            before_blocks.get(title, [])
            if before is not None
            else after_map.get(title, [])
        )
        new = after_map.get(title, [])
        lines: list[dict[str, str]] = []
        matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
        for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
            if tag == "equal":
                lines += [
                    {"text": text, "change": "same"} for text in new[new_start:new_end]
                ]
                continue
            lines += [
                {"text": text, "change": "removed"} for text in old[old_start:old_end]
            ]
            lines += [
                {"text": text, "change": "added"} for text in new[new_start:new_end]
            ]
        result.append({"title": title, "lines": lines})
    return result


def _overview_rules(pipeline: str) -> tuple[set[str], Callable[[str], Any]]:
    """Block titles and strict parser of the pipeline that published the text.

    The next daily update reads the edited background back with the same
    parser, so a v1 background keeps its v1 category headings.
    """

    if pipeline == "v1":
        from .memory import layer2_runtime

        return set(layer2_runtime.legacy.CATEGORIES), (
            layer2_runtime._parse_overview_sections
        )
    from .memory.layer2_v2 import parse_overview

    _, titles = _layer2_titles()
    return titles, parse_overview


def validate_overview(text: str, pipeline: str = "v2") -> None:
    """Mirror the pipeline's own overview parser with line numbers for the user.

    ``pipeline`` is the one that published the current background: ``v2``
    (``layer2_v2.parse_overview``) or ``v1`` (the rolling-base parser of
    ``layer2_runtime``, whose headings are English category names).
    """

    from .memory.layer2_runtime import Layer2RuntimeError

    titles, parse_overview = _overview_rules(pipeline)
    current: str | None = None
    block_has_bullet = False
    bullets = 0
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        if line.startswith("### "):
            if line[4:].strip() not in titles:
                raise ClientFilesError(
                    "layer2_invalid",
                    target="layer2",
                    reason="unknown_title",
                    line=number,
                )
            current = line[4:].strip()
            block_has_bullet = False
            continue
        if current is None:
            raise ClientFilesError(
                "layer2_invalid", target="layer2", reason="outside_block", line=number
            )
        if line.startswith("- "):
            if not line[2:].strip():
                raise ClientFilesError(
                    "layer2_invalid", target="layer2", reason="empty_line", line=number
                )
            bullets += 1
            block_has_bullet = True
        elif not block_has_bullet:
            raise ClientFilesError(
                "layer2_invalid", target="layer2", reason="missing_dash", line=number
            )
    if not bullets:
        raise ClientFilesError("layer2_invalid", target="layer2", reason="empty")
    try:
        parse_overview(text)
    except Layer2RuntimeError:
        raise ClientFilesError(
            "layer2_invalid", target="layer2", reason="unparseable"
        ) from None


# ------------------------------------------------------------------ event text


@dataclass(frozen=True)
class EventText:
    type: str
    title: str
    time: str
    description: str
    source: str
    # The "景：" line of a v25 card (the text after the label); None for a card without one.
    # The client has no edit box for it: an edit of the title, type or description keeps it.
    scene: str | None = None
    language: str = "zh"


def parse_event_text(text: str) -> EventText:
    content = text.replace("\r\n", "\n").strip()
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", content)]
    header = paragraphs[0] if paragraphs else ""

    def field(name: str) -> str | None:
        match = card_field_pattern(name).search(header)
        return match.group(1).strip() if match else None

    type_match = card_field_pattern("type").search(header)
    language = next(
        (
            language for language in ("en", "ja")
            if type_match and type_match[0].startswith(card_label_prefixes("type", language))
        ),
        "zh",
    )
    kind = field("type") or ""

    description: list[str] = []
    source_index = len(paragraphs)
    for index, part in enumerate(paragraphs[1:], start=1):
        if card_field_pattern("source").match(part):
            source_index = index
            break
        description.append(part)
    return EventText(
        type=parse_card_type(kind) or kind,
        title=field("title") or "",
        time=field("time") or "",
        description="\n".join(description),
        source="\n\n".join(paragraphs[source_index:]),
        scene=field("scene"),
        language=language,
    )


def render_event_text(event: EventText) -> str:
    language = event.language
    kind = card_type(event.type, language) if event.type in EVENT_TYPES else event.type
    return "\n".join(
        [
            card_label("type", language) + kind,
            card_label("title", language) + event.title,
            card_label("time", language) + event.time,
            # Only a card that has a scene gets the line, and never an empty one.
            *([card_label("scene", language) + event.scene] if event.scene else []),
            "",
            event.description,
            "",
            event.source,
            "",
        ]
    )


def _clean_event_title(value: Any) -> str:
    if not isinstance(value, str):
        raise ClientFilesError("bad_request", target="events")
    title = value.strip()
    if not title:
        raise ClientFilesError("event_invalid", target="events", reason="title_empty")
    if "\n" in title or "\r" in title:
        raise ClientFilesError("event_invalid", target="events", reason="title_newline")
    if len(title) > MAX_EVENT_TITLE_CHARS:
        raise ClientFilesError(
            "event_invalid", target="events", reason="title_too_long"
        )
    return title


def _clean_event_description(value: Any) -> str:
    if not isinstance(value, str):
        raise ClientFilesError("bad_request", target="events")
    lines = [
        line.rstrip()
        for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    # Retrieval reads only the second paragraph, so blank lines are folded.
    text = "\n".join(line for line in lines if line.strip()).strip()
    if not text:
        raise ClientFilesError(
            "event_invalid", target="events", reason="description_empty"
        )
    if len(text) > MAX_EVENT_DESCRIPTION_CHARS:
        raise ClientFilesError(
            "event_invalid", target="events", reason="description_too_long"
        )
    if _EVENT_FIELD_LINE.search(text):
        raise ClientFilesError(
            "event_invalid", target="events", reason="description_field_line"
        )
    return text


def _event_reason(code: str) -> str:
    if code.startswith("manual_event_title_invalid"):
        return "title_duplicate"
    if code.startswith("manual_event_summary_missing"):
        return "description_empty"
    if code.startswith("manual_event_filename"):
        return "filename"
    return "invalid"


def _events_digest(items: list[dict[str, Any]]) -> str:
    lines = sorted(f"{item['file']}\t{item['sha256']}" for item in items)
    return _sha256_bytes("\n".join(lines).encode("utf-8"))


# --------------------------------------------------------------- library names


def _clean_library_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ClientFilesError("bad_request", target="library")
    name = value.strip()
    stem = name.split(".")[0].upper() if name else ""
    if (
        not name
        or name in {".", ".."}
        or name.startswith(".")
        or name.endswith(".")
        or _BAD_NAME.search(name)
        or stem in _RESERVED_NAMES
    ):
        raise ClientFilesError("name_invalid", target="library")
    if len(name) > MAX_LIBRARY_NAME_CHARS:
        raise ClientFilesError("name_too_long", target="library")
    return name


# ------------------------------------------------------------------- prepared


@dataclass
class _PreparedCompaction:
    summary_path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    summary: str
    diary_text: str


@dataclass
class _PreparedLayer2:
    path: Path
    data: bytes


@dataclass
class _PreparedCustomRules:
    path: Path
    data: bytes
    changed: bool


@dataclass
class _PreparedEvents:
    day: str
    target: Path
    event_dir: Path
    edits: dict[str, tuple[str, bytes]]
    deletes: list[str]


class ClientFilesAPI:
    """Owns the four ``settings-memory-*`` / ``settings-library-*`` messages."""

    def __init__(
        self,
        *,
        history_root: str | Path | None = None,
        library_root: str | Path | None = None,
        running_jobs: RunningJobs | None = None,
        enable_proxy: bool = False,
        recycle: Callable[[Path], None] = send_to_recycle_bin,
    ) -> None:
        self._history_root = history_root
        self._library_root = library_root
        self._running_jobs = running_jobs or (lambda: set())
        self.enable_proxy = enable_proxy
        self._recycle = recycle
        self._write_lock = asyncio.Lock()

    # ------------------------------------------------------------- transport

    def history_root(self) -> Path:
        return resolve_character_history_root(self._history_root).resolve()

    def library_root(self) -> Path:
        return file_library.get_library_root(self._library_root)

    async def handle(self, websocket, message: dict) -> None:
        kind = message.get("type")
        reply_type = REPLY_TYPES.get(kind, "settings-memory-snapshot")
        refusal = None
        try:
            refusal = local_refusal_reason(websocket, enable_proxy=self.enable_proxy)
            if refusal is not None:
                raise ClientFilesError("not_local")
            if kind == "settings-memory-read":
                body = await asyncio.to_thread(self.read_memory, message.get("day"))
            elif kind == "settings-memory-apply":
                async with self._write_lock:
                    body = await asyncio.to_thread(self.apply_memory, message)
            elif kind == "settings-library-read":
                body = await asyncio.to_thread(
                    self.read_library, message.get("kind"), message.get("folder")
                )
            elif kind == "settings-library-apply":
                async with self._write_lock:
                    body = await asyncio.to_thread(self.apply_library, message)
            else:
                raise ClientFilesError("bad_request")
            reply = {"type": reply_type, "ok": True, **body}
        except ClientFilesError as exc:
            reply = {"type": reply_type, "ok": False, "error": exc.payload()}
            if exc.code == "not_local":
                log_settings_refusal(websocket, "not_local", reason=refusal)
            else:
                logger.info(
                    "[记忆与相册] {} 没有通过：{} {}",
                    kind,
                    exc.code,
                    exc.detail.get("reason", ""),
                )
        except Exception as exc:
            reply = {"type": reply_type, "ok": False, "error": {"code": "write_failed"}}
            logger.warning("[记忆与相册] {} 出错：{}", kind, type(exc).__name__)
        try:
            await websocket.send_text(
                json.dumps(reply, ensure_ascii=False, allow_nan=False)
            )
        except Exception as exc:
            logger.warning("[记忆与相册] 回复发送失败：{}", type(exc).__name__)

    # ----------------------------------------------------------------- memory

    def _running(self) -> set[tuple[str, str]]:
        try:
            return set(self._running_jobs())
        except Exception:
            return set()

    @staticmethod
    def _memory_days(history: Path) -> list[str]:
        diaries = history / "diaries"
        if not diaries.is_dir():
            return []
        days = []
        for path in diaries.iterdir():
            match = _DIARY_NAME.fullmatch(path.name)
            if match and path.is_file() and path.stat().st_size > 0:
                days.append(match.group(1))
        return sorted(days, reverse=True)[:MAX_MEMORY_DAYS]

    def read_memory(self, requested_day: Any = None) -> dict[str, Any]:
        history = self.history_root()
        if requested_day is not None:
            _valid_day(requested_day)
        days = self._memory_days(history)
        day = requested_day if requested_day in days else (days[0] if days else None)
        running = self._running()
        snapshot: dict[str, Any] = {
            "root": str(history),
            "days": days,
            "day": day,
            "folders": {
                "diaries": str(history / "diaries"),
                "compaction": str(history / compaction.COMPACTION_DIRECTORY_NAME),
                "layer2": str(history / LAYER2_DIRECTORY_NAME),
                "events": str(history / "events" / "child_events"),
                "backups": str(history / BACKUP_DIRECTORY_NAME),
            },
            # Not tied to a day: shown even before the first diary.
            "custom_rules": self._read_custom_rules(history),
        }
        if day is None:
            return {**snapshot, "compaction": None, "layer2": None, "events": None}
        return {
            **snapshot,
            "compaction": self._read_compaction(history, day),
            "layer2": self._read_layer2(history, day, running),
            "events": self._read_events(history, day, running),
        }

    @staticmethod
    def _read_custom_rules(history: Path) -> dict[str, Any]:
        """The custom instructions file (the mandatory response rules)."""

        result = load_mandatory_response_rules(history)
        state: dict[str, Any] = {
            "path": str(result.path),
            "status": result.diagnostics.get("status", "invalid"),
            "text": "",
            "sha256": None,
            "max_bytes": MAX_MANDATORY_RESPONSE_RULES_BYTES,
        }
        try:
            raw = result.path.read_bytes()
        except FileNotFoundError:
            return {**state, "status": "missing"}
        except OSError:
            return {**state, "status": "invalid"}
        state["sha256"] = _sha256_bytes(raw)
        if state["status"] in ("loaded", "empty"):
            try:
                text = raw.decode("utf-8")
            except UnicodeError:
                return {**state, "status": "invalid"}
            state["text"] = (
                text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
            )
        return state

    def _read_compaction(self, history: Path, day: str) -> dict[str, Any]:
        summary_path, manifest_path = compaction.publication_paths(history, day)
        diary = history / "diaries" / f"diary_{day}.txt"
        base: dict[str, Any] = {
            "path": str(summary_path),
            "items": [],
            "editable": False,
            "limits": {
                "max_items": compaction.MAX_ITEM_COUNT,
                "min_item_chars": 4,
                "max_item_chars": 520,
                "max_total_chars": compaction.MAX_SUMMARY_CHARS,
            },
        }
        if not summary_path.is_file() or not manifest_path.is_file():
            return {**base, "state": "missing"}
        raw = summary_path.read_bytes()
        try:
            text = raw.decode("utf-8").strip()
        except UnicodeError:
            return {**base, "state": "invalid", "sha256": _sha256_bytes(raw)}
        lines = text.splitlines()
        header_ok = bool(lines) and compaction.is_recent_diary_summary_heading(lines[0], day)
        if header_ok:
            language = next((lang for lang in ("en", "ja")
                             if lines[0].strip() == compaction.recent_diary_summary_heading(day, lang)), "zh")
            if language != "zh":
                base["language"] = language
                base["limits"]["max_item_chars"] = prose_character_limit(520, language)
        items = [
            line.strip()[2:].strip() if line.strip().startswith("- ") else line.strip()
            for line in lines[1 if header_ok else 0 :]
            if line.strip()
        ]
        manifest = _read_json_dict(manifest_path)
        diary_text = ""
        if diary.is_file():
            diary_text = diary.read_text(encoding="utf-8").strip()
        manifest_ok = (
            manifest is not None
            and manifest.get("status") == "published"
            and manifest.get("memory_day") == day
            and bool(diary_text)
        )
        if not manifest_ok:
            state = "invalid"
        elif manifest.get("diary_sha256") != compaction._sha256_text(diary_text):
            state = "stale"
        elif not header_ok:
            state = "invalid"
        elif manifest.get("content_origin") == "human_edited" or manifest.get(
            "summary_sha256"
        ) != compaction._sha256_text(text):
            state = "edited"
        else:
            state = "ok"
        return {
            **base,
            "state": state,
            "items": items,
            "sha256": _sha256_bytes(raw),
            "editable": manifest_ok and state != "stale",
            "diary_characters": len(diary_text),
        }

    @staticmethod
    def _layer2_publications(layer2_root: Path) -> list[dict[str, Any]]:
        publications = layer2_root / "publications"
        if not publications.is_dir():
            return []
        found = []
        for folder in publications.iterdir():
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            manifest = _read_json_dict(folder / "manifest.json")
            if manifest is None or manifest.get("status") != "published":
                continue
            as_of = manifest.get("as_of_date")
            files = manifest.get("files")
            entry = (
                files.get("model_facing_overview") if isinstance(files, dict) else None
            )
            name = entry.get("name") if isinstance(entry, dict) else None
            if (
                not isinstance(as_of, str)
                or not isinstance(name, str)
                or "/" in name
                or "\\" in name
            ):
                continue
            try:
                overview = (folder / name).read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                continue
            found.append(
                {
                    "as_of": as_of,
                    "published_at": str(manifest.get("published_at") or ""),
                    "folder": folder.resolve(),
                    "overview": overview,
                    # Same rule as the runtime: only v2 manifests say so.
                    "pipeline": "v2" if manifest.get("pipeline") == "v2" else "v1",
                }
            )
        return sorted(
            found,
            key=lambda item: (item["as_of"], item["published_at"], item["folder"].name),
        )

    def _layer2_busy(self, layer2_root: Path, running: set[tuple[str, str]]) -> bool:
        if any(kind == "layer2" for kind, _ in running):
            return True
        locks = layer2_root / "locks"
        return locks.is_dir() and any(locks.glob("*.lock"))

    def _read_layer2(
        self, history: Path, day: str, running: set[tuple[str, str]]
    ) -> dict[str, Any]:
        root = history / LAYER2_DIRECTORY_NAME
        current_path = root / CURRENT_CONTEXT_NAME
        busy = self._layer2_busy(root, running)
        canonical, _ = _layer2_titles()
        base: dict[str, Any] = {
            "path": str(current_path),
            "blocks": [],
            "editable": False,
            "is_current": False,
            "before_date": None,
            # Older files may still use earlier block titles; the page maps
            # them the same way the diff above does.
            "title_aliases": {old: new for old, new in canonical.items() if old != new},
        }
        publications = self._layer2_publications(root)
        same_day = [item for item in publications if item["as_of"] == day]
        if not same_day:
            return {
                **base,
                "state": "running" if ("layer2", day) in running else "missing",
            }
        target = same_day[-1]
        earlier = [item for item in publications if item["as_of"] < day]
        before = earlier[-1] if earlier else None
        pointer = _read_json_dict(root / "current.json") or {}
        pointer_folder = pointer.get("publication")
        is_current = (
            isinstance(pointer_folder, str)
            and (root / pointer_folder).resolve() == target["folder"]
        )
        after = target["overview"]
        sha256 = None
        markers_ok = False
        if is_current and current_path.is_file():
            raw = current_path.read_bytes()
            sha256 = _sha256_bytes(raw)
            try:
                extracted = extract_overview(raw.decode("utf-8"))
            except UnicodeError:
                extracted = None
            if extracted is not None:
                after = extracted
                markers_ok = True
        editable = is_current and markers_ok and not busy
        return {
            **base,
            "state": "running" if busy and is_current else "ok",
            "is_current": is_current,
            "editable": editable,
            "pipeline": target["pipeline"],
            "before_date": before["as_of"] if before else None,
            "blocks": diff_overviews(before["overview"] if before else None, after),
            "overview": after if editable else None,
            "sha256": sha256,
        }

    def _read_events(
        self, history: Path, day: str, running: set[tuple[str, str]]
    ) -> dict[str, Any]:
        target = history / "events" / "child_events" / day
        event_dir = target / child_events.EVENT_DIRECTORY_NAME
        status = child_events.daily_child_event_publication_status(day, history)
        items = []
        if event_dir.is_dir():
            for path in sorted(event_dir.glob("*.txt"), key=lambda item: item.name):
                raw = path.read_bytes()
                parsed = parse_event_text(raw.decode("utf-8", errors="replace"))
                items.append(
                    {
                        "file": path.name,
                        "title": parsed.title,
                        "type": parsed.type,
                        "description": parsed.description,
                        "sha256": _sha256_bytes(raw),
                    }
                )
        running_now = ("events", day) in running
        state = "running" if running_now else status
        return {
            "state": state,
            "editable": status in {"current", "modified"} and not running_now,
            "dir": str(event_dir),
            "items": items,
            "digest": _events_digest(items),
        }

    def apply_memory(self, message: dict) -> dict[str, Any]:
        dry_run = message.get("dry_run") is True
        history = self.history_root()
        running = self._running()
        changes = {key: message.get(key) for key in ("compaction", "layer2", "events")}
        rules_change = message.get("custom_rules")
        day_changes = any(value is not None for value in changes.values())
        if not day_changes and rules_change is None:
            raise ClientFilesError("bad_request")
        # Custom rules are not tied to a day, so saving only them needs none.
        day = (
            _valid_day(message.get("day"))
            if day_changes or message.get("day") is not None
            else None
        )
        prepared_rules = (
            self._prepare_custom_rules(history, rules_change)
            if rules_change is not None
            else None
        )
        prepared_compaction = (
            self._prepare_compaction(history, day, changes["compaction"])
            if changes["compaction"] is not None
            else None
        )
        prepared_layer2 = (
            self._prepare_layer2(history, day, changes["layer2"], running)
            if changes["layer2"] is not None
            else None
        )
        prepared_events = (
            self._prepare_events(history, day, changes["events"], running)
            if changes["events"] is not None
            else None
        )
        if dry_run:
            return {"day": day, "dry_run": True}

        to_backup: list[Path] = []
        if prepared_compaction:
            to_backup += [
                prepared_compaction.summary_path,
                prepared_compaction.manifest_path,
            ]
        if prepared_layer2:
            to_backup.append(prepared_layer2.path)
        if prepared_events:
            to_backup += [
                prepared_events.event_dir / name for name in prepared_events.edits
            ]
            to_backup += [
                prepared_events.event_dir / name for name in prepared_events.deletes
            ]
            to_backup.append(prepared_events.target / child_events.MANIFEST_FILENAME)
        if prepared_rules and prepared_rules.changed:
            to_backup.append(prepared_rules.path)
        backup = self._backup(history, to_backup)

        written = []
        if prepared_rules and prepared_rules.changed:
            prepared_rules.path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(prepared_rules.path, prepared_rules.data)
            written.append("custom_rules")
        if prepared_compaction:
            _write_atomic(
                prepared_compaction.summary_path,
                (prepared_compaction.summary + "\n").encode("utf-8"),
            )
            compaction._accept_manual_summary_manifest(
                prepared_compaction.manifest_path,
                prepared_compaction.manifest,
                summary=prepared_compaction.summary,
                diary_text=prepared_compaction.diary_text,
            )
            written.append("compaction")
        if prepared_layer2:
            _write_atomic(prepared_layer2.path, prepared_layer2.data)
            written.append("layer2")
        if prepared_events:
            self._apply_events(history, prepared_events)
            written.append("events")
        logger.info(
            "[记忆与相册] {} 已保存：{}", day or "自定义指令", "、".join(written)
        )
        return {"day": day, "written": written, "backup": str(backup)}

    def _prepare_custom_rules(self, history: Path, change: Any) -> _PreparedCustomRules:
        """Check a new custom rules text against the file the page last read."""

        if not isinstance(change, dict) or not isinstance(change.get("text"), str):
            raise ClientFilesError("bad_request", target="custom_rules")
        expected = change.get("sha256")
        if expected is not None and not isinstance(expected, str):
            raise ClientFilesError("bad_request", target="custom_rules")
        path = history / LAYER2_DIRECTORY_NAME / MANDATORY_RESPONSE_RULES_NAME
        try:
            raw: bytes | None = path.read_bytes()
        except FileNotFoundError:
            raw = None
        # None = the page saw no file; a different file now means someone
        # else changed it after the page read it.
        if expected != (_sha256_bytes(raw) if raw is not None else None):
            raise ClientFilesError("changed_on_disk", target="custom_rules")
        body = change["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
        # Keep a hand-edited file's own line ending and BOM.
        newline = "\r\n" if raw and b"\r\n" in raw else "\n"
        bom = b"\xef\xbb\xbf" if raw and raw.startswith(b"\xef\xbb\xbf") else b""
        data = (
            bom + (body + "\n").replace("\n", newline).encode("utf-8") if body else b""
        )
        if len(data) > MAX_MANDATORY_RESPONSE_RULES_BYTES:
            raise ClientFilesError(
                "custom_rules_invalid", target="custom_rules", reason="too_large"
            )
        # Saving an empty text where there is no file creates nothing.
        changed = data != raw and not (raw is None and not data)
        return _PreparedCustomRules(path, data, changed)

    def _backup(self, history: Path, paths: list[Path]) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = history / BACKUP_DIRECTORY_NAME / f"{stamp}-{uuid.uuid4().hex[:6]}"
        for path in paths:
            if not path.is_file():
                continue
            destination = backup / path.resolve().relative_to(history)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        return backup

    def _prepare_compaction(
        self, history: Path, day: str, change: Any
    ) -> _PreparedCompaction:
        if not isinstance(change, dict):
            raise ClientFilesError("bad_request", target="compaction")
        items = change.get("items")
        if (
            not isinstance(items, list)
            or len(items) > 200
            or not all(isinstance(item, str) for item in items)
        ):
            raise ClientFilesError("bad_request", target="compaction")
        state = self._read_compaction(history, day)
        if not state["editable"]:
            raise ClientFilesError(
                "not_editable", target="compaction", reason=state["state"]
            )
        if change.get("sha256") != state.get("sha256"):
            raise ClientFilesError("changed_on_disk", target="compaction")
        summary_path, manifest_path = compaction.publication_paths(history, day)
        manifest = _read_json_dict(manifest_path)
        diary_text = (
            (history / "diaries" / f"diary_{day}.txt")
            .read_text(encoding="utf-8")
            .strip()
        )
        cleaned = [" ".join(item.split()) for item in items]
        cleaned = [item for item in cleaned if item]
        summary = "\n".join(
            [compaction.recent_diary_summary_heading(day, state.get("language", "zh")),
             *(f"- {item}" for item in cleaned)]
        )
        try:
            compaction._validate_manual_summary(
                summary, memory_day=day, diary_text=diary_text
            )
        except compaction.ManualCompactionEditError as exc:
            raise ClientFilesError(
                "compaction_invalid",
                target="compaction",
                **self._compaction_reason(str(exc), summary),
            ) from None
        return _PreparedCompaction(
            summary_path, manifest_path, manifest or {}, summary, diary_text
        )

    @staticmethod
    def _compaction_reason(code: str, summary: str) -> dict[str, Any]:
        count = re.search(r"item_count_invalid:(\d+)", code)
        if count:
            return {"reason": "item_count", "count": int(count.group(1))}
        item = re.search(r"item_(\d+)_length_invalid", code)
        if item:
            return {"reason": "item_length", "item": int(item.group(1))}
        if "too_long" in code:
            return {"reason": "too_long", "length": len(summary)}
        if "did_not_compress" in code:
            return {"reason": "did_not_compress"}
        return {"reason": "invalid"}

    def _prepare_layer2(
        self, history: Path, day: str, change: Any, running: set[tuple[str, str]]
    ) -> _PreparedLayer2:
        if not isinstance(change, dict) or not isinstance(change.get("overview"), str):
            raise ClientFilesError("bad_request", target="layer2")
        overview = change["overview"]
        if len(overview.encode("utf-8")) > MAX_CURRENT_CONTEXT_BYTES:
            raise ClientFilesError(
                "layer2_invalid", target="layer2", reason="too_large"
            )
        state = self._read_layer2(history, day, running)
        if state["state"] == "running":
            raise ClientFilesError("running", target="layer2")
        if not state["editable"]:
            raise ClientFilesError("not_editable", target="layer2")
        path = history / LAYER2_DIRECTORY_NAME / CURRENT_CONTEXT_NAME
        raw = path.read_bytes()
        if change.get("sha256") != _sha256_bytes(raw):
            raise ClientFilesError("changed_on_disk", target="layer2")
        normalized = overview.replace("\r\n", "\n").replace("\r", "\n").strip()
        validate_overview(normalized, pipeline=state["pipeline"])
        text = raw.decode("utf-8")
        start = text.find(START_MARKER)
        end = text.rfind(END_MARKER)
        if start < 0 or end <= start:
            raise ClientFilesError("not_editable", target="layer2", reason="markers")
        newline = "\r\n" if "\r\n" in text else "\n"
        body = normalized.replace("\n", newline)
        updated = (
            text[: start + len(START_MARKER)] + newline + body + newline + text[end:]
        )
        data = updated.encode("utf-8")
        if len(data) > MAX_CURRENT_CONTEXT_BYTES:
            raise ClientFilesError(
                "layer2_invalid", target="layer2", reason="too_large"
            )
        return _PreparedLayer2(path, data)

    def _prepare_events(
        self, history: Path, day: str, change: Any, running: set[tuple[str, str]]
    ) -> _PreparedEvents:
        if not isinstance(change, dict) or not isinstance(change.get("ops"), list):
            raise ClientFilesError("bad_request", target="events")
        operations = change["ops"]
        if len(operations) > MAX_OPERATIONS or not all(
            isinstance(op, dict) for op in operations
        ):
            raise ClientFilesError("bad_request", target="events")
        state = self._read_events(history, day, running)
        if state["state"] == "running":
            raise ClientFilesError("running", target="events")
        if not state["editable"]:
            raise ClientFilesError(
                "not_editable", target="events", reason=state["state"]
            )
        if change.get("digest") != state["digest"]:
            raise ClientFilesError("changed_on_disk", target="events")
        target = history / "events" / "child_events" / day
        event_dir = target / child_events.EVENT_DIRECTORY_NAME
        current = {item["file"] for item in state["items"]}
        edits: dict[str, tuple[str, bytes]] = {}
        deletes: list[str] = []
        seen: set[str] = set()
        for operation in operations:
            name = operation.get("file")
            action = operation.get("action")
            if name not in current or name in seen or action not in {"edit", "delete"}:
                raise ClientFilesError("bad_request", target="events")
            seen.add(name)
            if action == "delete":
                deletes.append(name)
                continue
            original = parse_event_text((event_dir / name).read_text(encoding="utf-8"))
            try:
                title = _clean_event_title(operation.get("title"))
            except ClientFilesError as exc:
                exc.detail["file"] = name
                raise
            kind = operation.get("type")
            if kind not in EVENT_TYPES:
                raise ClientFilesError(
                    "event_invalid", target="events", reason="type", file=name
                )
            try:
                description = _clean_event_description(operation.get("description"))
            except ClientFilesError as exc:
                exc.detail["file"] = name
                raise
            if (title, kind, description) == (
                original.title,
                original.type,
                original.description,
            ):
                continue
            updated = EventText(
                kind,
                title,
                original.time,
                description,
                original.source,
                original.scene,
                original.language,
            )
            new_name = name
            if title != original.title:
                new_name = (
                    f"{day}_{child_events._safe_title(title, language=original.language)}.txt"
                )
            edits[name] = (new_name, render_event_text(updated).encode("utf-8"))

        final: dict[str, bytes] = {}
        taken: dict[str, str] = {}
        for name in sorted(current):
            if name in deletes:
                continue
            new_name, data = edits.get(name, (name, b""))
            if not data:
                data = (event_dir / name).read_bytes()
            key = new_name.casefold()
            if key in taken:
                raise ClientFilesError(
                    "event_invalid",
                    target="events",
                    reason="title_duplicate",
                    file=name,
                )
            taken[key] = name
            final[new_name] = data

        diary = history / "diaries" / f"diary_{day}.txt"
        check_root = history / BACKUP_DIRECTORY_NAME
        check_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="event-check-", dir=check_root
        ) as temporary:
            simulated = Path(temporary) / day
            simulated_dir = simulated / child_events.EVENT_DIRECTORY_NAME
            simulated_dir.mkdir(parents=True)
            for name, data in final.items():
                (simulated_dir / name).write_bytes(data)
            try:
                child_events._validate_manual_event_files(simulated, day, diary)
            except child_events.ValidationError as exc:
                raise ClientFilesError(
                    "event_invalid", target="events", reason=_event_reason(str(exc))
                ) from None
        return _PreparedEvents(day, target, event_dir, edits, deletes)

    def _apply_events(self, history: Path, prepared: _PreparedEvents) -> None:
        nonce = uuid.uuid4().hex[:8]
        staged: dict[str, Path] = {}
        moved_away: list[Path] = []
        try:
            # 1. Write every edited file next to the event folder first.
            for index, (old, (_, data)) in enumerate(prepared.edits.items()):
                temporary = prepared.target / f".client-edit-{nonce}-{index}.tmp"
                temporary.write_bytes(data)
                staged[old] = temporary
            # 2. Recycle deletions before any new name could land on them.
            for name in prepared.deletes:
                self._recycle(prepared.event_dir / name)
            # 3. Move renamed originals aside so swapped names never collide.
            for old, (new, _) in prepared.edits.items():
                if new != old:
                    aside = (
                        prepared.target
                        / f".client-edit-{nonce}-old-{len(moved_away)}.tmp"
                    )
                    os.replace(prepared.event_dir / old, aside)
                    moved_away.append(aside)
            # 4. Put the new versions in place.
            for old, (new, _) in prepared.edits.items():
                os.replace(staged.pop(old), prepared.event_dir / new)
        except RecycleBinError as exc:
            raise ClientFilesError(
                "trash_failed", target="events", reason=str(exc)
            ) from None
        finally:
            for temporary in staged.values():
                temporary.unlink(missing_ok=True)
        for aside in moved_away:
            aside.unlink(missing_ok=True)
        try:
            child_events.accept_manual_child_event_edits(prepared.day, history)
        except child_events.ChildEventError as exc:
            raise ClientFilesError(
                "accept_failed", target="events", reason=_event_reason(str(exc))
            ) from None

    # ---------------------------------------------------------------- library

    def _kind_root(self, root: Path, kind: Any) -> tuple[str, Path]:
        if kind not in LIBRARY_TOPS:
            raise ClientFilesError("bad_request", target="library")
        top = LIBRARY_TOPS[kind]
        return top, root / top

    @staticmethod
    def _visible(root: Path, path: Path) -> bool:
        return not any(part.startswith(".") for part in path.relative_to(root).parts)

    def read_library(self, kind: Any, folder: Any = None) -> dict[str, Any]:
        root = file_library.ensure_library_structure(self._library_root)
        top, kind_root = self._kind_root(root, kind)
        folders = []
        newest: tuple[float, str] | None = None
        candidates = [kind_root] + sorted(
            (
                path
                for path in kind_root.rglob("*")
                if path.is_dir() and self._visible(root, path)
            ),
            key=lambda path: path.relative_to(kind_root).as_posix().casefold(),
        )
        for path in candidates:
            files = [
                item
                for item in path.iterdir()
                if item.is_file() and file_library.kind_for_filename(item.name) == kind
            ]
            relative = path.relative_to(root).as_posix()
            folders.append(
                {
                    "path": relative,
                    "name": path.name,
                    "depth": len(path.relative_to(kind_root).parts),
                    "count": len(files),
                }
            )
            for item in files:
                modified = item.stat().st_mtime
                if newest is None or modified > newest[0]:
                    newest = (modified, relative)
        known = {item["path"] for item in folders}
        if isinstance(folder, str) and folder in known:
            selected = folder
        elif newest is not None:
            selected = newest[1]
        else:
            selected = folders[1]["path"] if len(folders) > 1 else top
        selected_path = root / selected
        files = []
        for item in sorted(
            selected_path.iterdir(), key=lambda path: path.name.casefold()
        ):
            if not item.is_file() or file_library.kind_for_filename(item.name) != kind:
                continue
            stat = item.stat()
            files.append(
                {
                    "name": item.name,
                    "path": item.relative_to(root).as_posix(),
                    "abs_path": str(item),
                    "size": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime)
                    .astimezone()
                    .isoformat(timespec="seconds"),
                }
            )
        return {
            "root": str(root),
            "kind": kind,
            "top": top,
            "folders": folders,
            "folder": selected,
            "folder_abs_path": str(selected_path),
            "files": files,
        }

    def _library_file(self, root: Path, relative: Any) -> tuple[str, Path, str]:
        if not isinstance(relative, str):
            raise ClientFilesError("bad_request", target="library")
        try:
            safe = file_library._safe_relative_path(relative)
            path = file_library._path_for_relative(root, safe)
        except ValueError:
            raise ClientFilesError("path_invalid", target="library") from None
        top = safe.split("/", 1)[0]
        if (
            top not in LIBRARY_TOPS.values()
            or not path.is_file()
            or not self._visible(root, path)
        ):
            raise ClientFilesError("not_found", target="library", path=relative)
        return safe, path, top

    def _library_folder(
        self, root: Path, relative: Any, planned: set[str]
    ) -> tuple[str, Path]:
        if not isinstance(relative, str):
            raise ClientFilesError("bad_request", target="library")
        try:
            safe = file_library._safe_relative_path(relative)
            path = file_library._path_for_relative(root, safe)
        except ValueError:
            raise ClientFilesError("path_invalid", target="library") from None
        if safe.split("/", 1)[0] not in LIBRARY_TOPS.values() or not self._visible(
            root, path
        ):
            raise ClientFilesError("path_invalid", target="library")
        if not path.is_dir() and safe.casefold() not in planned:
            raise ClientFilesError("not_found", target="library", path=relative)
        return safe, path

    def apply_library(self, message: dict) -> dict[str, Any]:
        """Check, then carry out, one save of the library page.

        Every path in the operations is the path before saving. The order on
        disk is: new folders, then file renames and moves, then folder renames
        (deepest first, so a renamed folder's renamed subfolders move along),
        then deletes at the paths the renames left them.
        """
        operations = message.get("ops")
        if (
            not isinstance(operations, list)
            or not operations
            or len(operations) > MAX_OPERATIONS
            or not all(isinstance(op, dict) for op in operations)
        ):
            raise ClientFilesError("bad_request", target="library")
        dry_run = message.get("dry_run") is True
        root = file_library.ensure_library_structure(self._library_root)
        planned: set[str] = set()
        mkdirs: list[Path] = []
        moves: list[tuple[Path, Path]] = []
        deletes: list[Path] = []
        folder_renames: list[tuple[Path, Path]] = []
        touched: set[str] = set()
        renamed_folders: set[str] = set()
        names: dict[str, set[str]] = {}

        def names_in(folder: str, path: Path) -> set[str]:
            key = folder.casefold()
            if key not in names:
                names[key] = (
                    {item.name.casefold() for item in path.iterdir()}
                    if path.is_dir()
                    else set()
                )
            return names[key]

        for operation in operations:
            action = operation.get("action")
            if action == "mkdir":
                parent, parent_path = self._library_folder(
                    root, operation.get("parent"), planned
                )
                name = _clean_library_name(operation.get("name"))
                existing = names_in(parent, parent_path)
                if name.casefold() in existing:
                    raise ClientFilesError("name_taken", target="library", name=name)
                existing.add(name.casefold())
                relative = f"{parent}/{name}"
                planned.add(relative.casefold())
                mkdirs.append(parent_path / name)
            elif action == "update":
                source, path, top = self._library_file(root, operation.get("path"))
                if source.casefold() in touched:
                    raise ClientFilesError("bad_request", target="library")
                touched.add(source.casefold())
                new_name = path.name
                if operation.get("name") is not None:
                    new_name = _clean_library_name(operation.get("name"))
                    if Path(new_name).suffix.casefold() != path.suffix.casefold():
                        raise ClientFilesError(
                            "extension_changed", target="library", path=source
                        )
                folder = source.rsplit("/", 1)[0]
                folder_path = path.parent
                if operation.get("folder") is not None:
                    folder, folder_path = self._library_folder(
                        root, operation.get("folder"), planned
                    )
                    if folder.split("/", 1)[0] != top:
                        raise ClientFilesError(
                            "wrong_kind", target="library", path=source
                        )
                destination = folder_path / new_name
                # Windows paths compare without case; a case-only rename is real.
                if str(destination) == str(path):
                    continue
                existing = names_in(folder, folder_path)
                same_file = folder.casefold() == source.rsplit("/", 1)[
                    0
                ].casefold() and (new_name.casefold() == path.name.casefold())
                if new_name.casefold() in existing and not same_file:
                    raise ClientFilesError(
                        "name_taken", target="library", name=new_name, path=source
                    )
                existing.add(new_name.casefold())
                moves.append((path, destination))
            elif action == "delete":
                source, path, _ = self._library_file(root, operation.get("path"))
                if source.casefold() in touched:
                    raise ClientFilesError("bad_request", target="library")
                touched.add(source.casefold())
                deletes.append(path)
            elif action == "rename_folder":
                # Only folders that already exist; a planned one is renamed by
                # planning it again under the new name.
                source, path = self._library_folder(root, operation.get("path"), set())
                parts = source.split("/")
                if len(parts) < 2 or (
                    len(parts) == 2 and parts[1].casefold() in _INBOX_KEYS
                ):
                    raise ClientFilesError(
                        "folder_protected", target="library", path=source
                    )
                if source.casefold() in renamed_folders:
                    raise ClientFilesError("bad_request", target="library")
                renamed_folders.add(source.casefold())
                name = _clean_library_name(operation.get("name"))
                if name == path.name:
                    continue
                existing = names_in(source.rsplit("/", 1)[0], path.parent)
                # Folders are renamed after new folders are made, so the old
                # name stays taken; a case-only rename keeps its own name.
                if (
                    name.casefold() in existing
                    and name.casefold() != path.name.casefold()
                ):
                    raise ClientFilesError(
                        "name_taken", target="library", name=name, path=source
                    )
                existing.add(name.casefold())
                folder_renames.append((path, path.parent / name))
            else:
                raise ClientFilesError("bad_request", target="library")
        if dry_run:
            return {"dry_run": True}
        folder_renames.sort(key=lambda pair: len(pair[0].parts), reverse=True)

        def after_renames(path: Path) -> Path:
            for old, new in folder_renames:
                try:
                    path = new / path.relative_to(old)
                except ValueError:
                    continue
            return path

        created: list[Path] = []
        moved: list[tuple[Path, Path]] = []
        renamed: list[tuple[Path, Path]] = []
        try:
            for folder in sorted(mkdirs, key=lambda path: len(path.parts)):
                folder.mkdir(parents=False, exist_ok=False)
                created.append(folder)
            for source, destination in moves:
                os.rename(source, destination)
                moved.append((source, destination))
            for source, destination in folder_renames:
                os.rename(source, destination)
                renamed.append((source, destination))
        except OSError as exc:
            # A file held open elsewhere: put back what already moved.
            for source, destination in reversed(renamed):
                try:
                    os.rename(destination, source)
                except OSError:
                    pass
            for source, destination in reversed(moved):
                try:
                    os.rename(destination, source)
                except OSError:
                    pass
            for folder in reversed(created):
                try:
                    folder.rmdir()
                except OSError:
                    pass
            raise ClientFilesError(
                "move_failed", target="library", reason=type(exc).__name__
            ) from None
        try:
            for path in deletes:
                self._recycle(after_renames(path))
        except RecycleBinError as exc:
            raise ClientFilesError(
                "trash_failed", target="library", reason=str(exc)
            ) from None
        logger.info(
            "[记忆与相册] 相册已保存：新建文件夹 {} 个，改名或挪动 {} 个，文件夹改名 {} 个，删除 {} 个",
            len(mkdirs),
            len(moves),
            len(folder_renames),
            len(deletes),
        )
        return {
            "created": len(mkdirs),
            "moved": len(moves),
            "renamed_folders": len(folder_renames),
            "deleted": len(deletes),
        }


__all__ = [
    "ClientFilesAPI",
    "ClientFilesError",
    "MESSAGE_TYPES",
    "diff_overviews",
    "extract_overview",
    "parse_event_text",
    "render_event_text",
    "validate_overview",
]
