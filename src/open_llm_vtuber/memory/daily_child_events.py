"""Generate and publish one day's child events with a configured LLM.

This module is deliberately separate from the live conversation pipeline.  The
backend may launch it after yesterday's diary is available, but event results
are not injected into chat.  A date is published only after strict validation;
failures remain in the installation's private cache directory for a later retry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from loguru import logger

from .memory_wire import wire_label
from ..config_manager.daily_child_event import DailyChildEventGenerationConfig
from ..data_paths import (
    config_path as default_config_path,
    resolve_character_history_root,
)
from ..prompt_locale import format_memory_date, localized_prompt_path, parse_memory_date
from .child_event_card import (
    card_field_pattern, card_field_value, card_label, card_type, parse_card_type,
)
from ..reply_language import reply_language_from_conf
from .daily_child_event_providers import (
    DailyChildEventGenerationResult,
    _try_unload_ollama,
    check_writer_route,
    default_daily_child_event_settings,
    generate_with_provider,
    load_daily_child_event_settings,
    online_writer_only,
)


EVENT_DIRECTORY_NAME = "\u4e8b\u4ef6TXT"
MOJIBAKE_EVENT_DIRECTORY_NAME = "\u6d5c\u5b29\u6b22TXT"
MANIFEST_FILENAME = "\u53d1\u5e03\u6e05\u5355.json"
PROMPT_VERSION = "v2.3-neutral"
SCHEMA_VERSION = 2
DEFAULT_WORK_ROOT = (
    Path(__file__).resolve().parents[3] / "cache" / "rinne_daily_child_event_pipeline"
)
PARENT_WATCH_SECONDS = 2


def default_work_root(work_root: str | Path | None = None) -> Path:
    """Resolve only the omitted default; explicit function/CLI paths win."""
    if work_root is not None:
        return Path(work_root)
    from ..data_paths import background_work_root

    return background_work_root("rinne_daily_child_event_pipeline", DEFAULT_WORK_ROOT)


PROMPT_ROOT = Path(__file__).with_name("prompts")
SYSTEM_PROMPT_PATH = PROMPT_ROOT / "child_event_system_v23.txt"
TASK_PROMPT_PATH = PROMPT_ROOT / "child_event_task_v23.txt"
CHECK_FIELDS = (
    "source_fact",
    "subject_check",
    "time_check",
    "location_check",
    "salience_check",
    "inference_check",
)
MEMORY_FIELDS = (
    "type",
    "title",
    "description",
    "why_independent",
    *CHECK_FIELDS,
)
DISCARDED_FIELDS = ("detail", "decision", "target_title", "reason")
_EDITABLE_EVENT_TYPE = card_field_pattern("type")
_EDITABLE_EVENT_NAME = card_field_pattern("title")
_EDITABLE_EVENT_TIME = card_field_pattern("time")
_EDITABLE_EVENT_SOURCE = card_field_pattern("diary")


class ChildEventError(RuntimeError):
    """Base error for a daily child-event run."""


class ValidationError(ChildEventError):
    """The model response or staged publication failed validation."""


class PublicationConflict(ChildEventError):
    """A date already contains data that this worker must not overwrite."""


class RunAlreadyActive(ChildEventError):
    """Another worker is already processing the same date."""


class WorkerInterrupted(ChildEventError):
    """The backend stopped this run before it could publish."""


@dataclass(frozen=True)
class ChildEventWorkerLaunch:
    """Process handle plus its durable machine-readable result path."""

    process: subprocess.Popen[bytes]
    memory_day: str
    result_path: Path
    publication_gate: Path | None = None
    hints_only: bool = False


def claim_publication_gate(path: Path, *, cancel: bool = False) -> bool:
    """Exactly one process wins: the child publishing or the parent stopping it."""
    try:
        with path.open("x", encoding="ascii") as marker:
            marker.write("cancel" if cancel else "publish")
    except FileExistsError:
        return False
    return True


def cancellation_claimed(path: Path) -> bool:
    try:
        return path.read_text(encoding="ascii") == "cancel"
    except FileNotFoundError:
        return False


def _string_schema(*, enum: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "string"}
    if enum is not None:
        schema["enum"] = enum
    return schema


def event_json_schema(
    memory_day: str, *, min_memories: int = 1, max_memories: int = 5, language='zh'
) -> dict[str, Any]:
    memory_properties = {
        field: _string_schema(
            enum=[wire_label("type", value, language) for value in ("事件", "瞬间")] if field == "type" else None
        )
        for field in MEMORY_FIELDS
    }
    discarded_properties = {
        field: _string_schema(
            enum=["merged", "routine_background", "future_plan", "not_salient"]
            if field == "decision"
            else None
        )
        for field in DISCARDED_FIELDS
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "memory_day",
            "day_richness",
            "memories",
            "merged_or_discarded",
        ],
        "properties": {
            "memory_day": {"type": "string", "enum": [memory_day]},
            "day_richness": {"type": "string"},
            "memories": {
                "type": "array",
                "minItems": min_memories,
                "maxItems": max_memories,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(MEMORY_FIELDS),
                    "properties": memory_properties,
                },
            },
            "merged_or_discarded": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(DISCARDED_FIELDS),
                    "properties": discarded_properties,
                },
            },
        },
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary basename short.  Repeating a long Chinese event title
    # here can cross the legacy Windows MAX_PATH limit even when the final path
    # itself is valid.
    temporary = path.with_name(f".{uuid.uuid4().hex[:12]}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def _write_json(path: Path, value: Any) -> None:
    _write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{timestamp} {message}\n")


def _load_prompts(memory_day: str, diary_text: str, language="zh") -> tuple[str, str]:
    system = localized_prompt_path(SYSTEM_PROMPT_PATH, language).read_text(encoding="utf-8")
    task = localized_prompt_path(TASK_PROMPT_PATH, language).read_text(encoding="utf-8")
    task = task.replace("{MEMORY_DAY}", memory_day).replace("{DIARY_TEXT}", diary_text)
    return system, task


def generate_with_ollama(
    memory_day: str,
    system_prompt: str,
    task_prompt: str,
    run_dir: Path,
) -> str:
    """Compatibility wrapper for callers that explicitly want default Ollama."""

    result = generate_with_provider(
        memory_day,
        system_prompt,
        task_prompt,
        run_dir,
        default_daily_child_event_settings(),
        event_json_schema(memory_day),
    )
    return result.text


def _require_exact_fields(
    value: dict[str, Any], required: tuple[str, ...], label: str
) -> None:
    actual = set(value)
    expected = set(required)
    if actual != expected:
        raise ValidationError(
            f"{label}_fields_mismatch:missing={sorted(expected - actual)}:"
            f"extra={sorted(actual - expected)}"
        )


def _require_nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label}_must_be_nonempty_string")
    return value.strip()


def _v23_japanese_review(normalized, memory_day, history, language, generate, run_dir):
    from .japanese_output import (
        background_source, event_characters, japanese_feedback, retained_japanese_characters,
        source_characters,
    )

    if language != "ja":
        return normalized
    with background_source(source_characters(history, (memory_day,), language)):
        def marks(result):
            return "".join(sorted(set("".join(event_characters(language, row) for row in result["memories"]))))

        before = marks(normalized)
        if not before:
            return normalized
        _append_log(run_dir / "run.log", f"RETRY japanese_characters:{before}")
        try:
            reply = generate(japanese_feedback(before), run_dir / "japanese-retry")
            repaired = validate_model_response(
                reply.text, memory_day, language=language, allow_json_object_echo=True,
            )
            if len(repaired["memories"]) == len(normalized["memories"]):
                normalized = repaired
            else:
                _append_log(run_dir / "run.log", "RETRY kept original event count")
        except (ValueError, RuntimeError) as exc:
            _append_log(run_dir / "run.log", f"RETRY kept original: {type(exc).__name__}")
        remaining = marks(normalized)
        retained_japanese_characters("events/v23", remaining)
        if remaining:
            _append_log(run_dir / "run.log", f"RETRY japanese_characters_retained:{remaining}")
        return normalized


def validate_model_response(
    text: str, memory_day: str, *, min_memories: int = 1, max_memories: int = 5,
    language="zh", allow_json_object_echo: bool = False,
) -> dict[str, Any]:
    """Parse JSON and validate every published field."""

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"invalid_json:line={exc.lineno}:column={exc.colno}:{exc.msg}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValidationError("root_must_be_object")
    if allow_json_object_echo and raw.get("type") == "json_object":
        # The provider may echo the requested response format at the root.
        del raw["type"]
    _require_exact_fields(
        raw,
        ("memory_day", "day_richness", "memories", "merged_or_discarded"),
        "root",
    )
    if raw["memory_day"] != memory_day:
        raise ValidationError(
            f"memory_day_mismatch:{raw['memory_day']!r}!={memory_day!r}"
        )
    day_richness = _require_nonempty_string(raw["day_richness"], "day_richness")
    memories = raw["memories"]
    if (
        not isinstance(memories, list)
        or not min_memories <= len(memories) <= max_memories
    ):
        raise ValidationError(f"memories_count_must_be_{min_memories}_to_{max_memories}")
    normalized_memories: list[dict[str, str]] = []
    for index, item in enumerate(memories, 1):
        if not isinstance(item, dict):
            raise ValidationError(f"memory_{index}_must_be_object")
        _require_exact_fields(item, MEMORY_FIELDS, f"memory_{index}")
        normalized = {
            field: _require_nonempty_string(item[field], f"memory_{index}.{field}")
            for field in MEMORY_FIELDS
        }
        normalized["type"] = wire_label("type", normalized["type"], language, decode=True)
        if normalized["type"] not in {"\u4e8b\u4ef6", "\u77ac\u95f4"}:
            raise ValidationError(f"memory_{index}.type_invalid")
        normalized_memories.append(normalized)
    discarded = raw["merged_or_discarded"]
    if not isinstance(discarded, list) or len(discarded) > 8:
        raise ValidationError("merged_or_discarded_must_be_list_max_8")
    normalized_discarded: list[dict[str, str]] = []
    for index, item in enumerate(discarded, 1):
        if not isinstance(item, dict):
            raise ValidationError(f"discarded_{index}_must_be_object")
        _require_exact_fields(item, DISCARDED_FIELDS, f"discarded_{index}")
        normalized: dict[str, str] = {}
        for field in DISCARDED_FIELDS:
            value = item[field]
            if not isinstance(value, str):
                raise ValidationError(f"discarded_{index}.{field}_must_be_string")
            normalized[field] = value.strip()
        if not normalized["detail"] or not normalized["reason"]:
            raise ValidationError(f"discarded_{index}_detail_and_reason_required")
        if normalized["decision"] not in {
            "merged",
            "routine_background",
            "future_plan",
            "not_salient",
        }:
            raise ValidationError(f"discarded_{index}.decision_invalid")
        normalized_discarded.append(normalized)
    return {
        "memory_day": memory_day,
        "day_richness": day_richness,
        "memories": normalized_memories,
        "merged_or_discarded": normalized_discarded,
    }


def _safe_title(title: str, language: str | None = None, *, sequence: bool = False) -> str:
    if language == "en" or (
        language is None and not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", title)
    ):
        sep = ","
    else:
        sep = "，"
    cleaned = re.sub(r'[\\/:*?"<>|]', sep, title).strip().rstrip(".")
    if not cleaned:
        raise ValidationError("empty_filename_after_sanitization")
    # Leave room for the date prefix, optional trial sequence and extension.
    title_limit = 64 - len("2026-05-15_.txt") - (3 if sequence else 0)
    if len(cleaned) > title_limit:
        suffix = "_" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:8]
        cleaned = cleaned[:title_limit - len(suffix)] + suffix
    return cleaned


SCENE_LABEL = "景："


def scene_line(item: dict[str, Any], language="zh") -> str:
    """The card's scene line for one event, or "" when the event has no scene words.

    Only v25 events carry ``scene_places`` and ``scene_things`` (words copied from the day's
    diary, the "door" that lets a spoken word bring the event back). The line is
    ``景：在<地点>、<地点>；<东西>、<东西>``; only places give ``景：在<地点>``, only things give
    ``景：<东西>``, neither gives no line at all. A place word that already starts with 在
    does not get a second one.
    """

    if language != "zh":
        parts = [
            ", ".join(item.get(field) or []) if language == "en" else "、".join(item.get(field) or [])
            for field in ("scene_places", "scene_things")
            if item.get(field)
        ]
        separator = "; " if language == "en" else "；"
        return card_label("scene", language) + separator.join(parts) if parts else ""

    places = [str(word).removeprefix("在") for word in item.get("scene_places") or []]
    places = [word for word in places if word]
    things = [str(word) for word in item.get("scene_things") or [] if str(word)]
    parts = []
    if places:
        parts.append("在" + "、".join(places))
    if things:
        parts.append("、".join(things))
    return SCENE_LABEL + "；".join(parts) if parts else ""


def _render_event(
    memory_day: str,
    item: dict[str, Any],
    diary_path: Path,
    language="zh",
) -> str:
    date_label = format_memory_date(date.fromisoformat(memory_day), language, with_year=True)
    scene = scene_line(item, language)
    return "\n".join(
        [
            card_label("type", language) + card_type(item["type"], language),
            card_label("title", language) + item["title"],
            card_label("time", language) + date_label,
            *([scene] if scene else []),
            "",
            item["description"],
            "",
            card_label("source", language),
            card_label("diary", language) + str(diary_path),
            "",
        ]
    )


def _render_review(
    memory_day: str,
    normalized: dict[str, Any],
    elapsed_seconds: float,
    diary_path: Path,
    generation_metadata: dict[str, Any] | None = None,
) -> str:
    label_date = date.fromisoformat(memory_day)
    date_label = f"{label_date.year}年{label_date.month}月{label_date.day}日"
    metadata = generation_metadata or {
        "llm_provider": "ollama_llm",
        "model": "mistral-small3.2:24b",
    }
    provider = str(metadata.get("llm_provider", "unknown_provider"))
    model = str(metadata.get("model", "unknown_model"))
    lines = [
        f"# {date_label} 事件整理：{provider} / {model} + v2.3",
        "",
        "本文件由每日子事件后台程序确定性渲染，供人工抽查。",
        "",
        f"- 模型接口：{provider}",
        f"- 模型：{model}",
        f"- 日记：{diary_path}",
        f"- 语义调用耗时：{elapsed_seconds:.3f} 秒",
        f"- 记忆数量：{len(normalized['memories'])}",
        "- 程序状态：parsed",
        "- 机械问题：无",
        "",
    ]
    for index, item in enumerate(normalized["memories"], 1):
        lines.extend(
            [
                f"### {index}. {item['title']}",
                "",
                f"类型：{item['type']}",
                "",
                item["description"],
                "",
                f"独立理由：{item['why_independent']}",
                "",
                "核对字段：",
                *[f"- {field}：{item[field]}" for field in CHECK_FIELDS],
                "",
            ]
        )
    lines.extend(["### 模型主动合并或舍弃的主要细节", ""])
    if normalized["merged_or_discarded"]:
        for item in normalized["merged_or_discarded"]:
            lines.append(f"- {item['detail']}：{item['decision']}；{item['reason']}")
    else:
        lines.append("- 未提供。")
    lines.append("")
    return "\n".join(lines)


def _read_publication_manifest(target: Path) -> dict[str, Any] | None:
    manifest_path = target / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return manifest if isinstance(manifest, dict) else None


def _validate_manual_event_files(
    target: Path,
    memory_day: str,
    diary_path: Path,
) -> list[Path]:
    """Validate the user-editable event TXT surface, including an empty day."""

    event_dir = target / EVENT_DIRECTORY_NAME
    if not event_dir.is_dir():
        raise ValidationError("manual_event_directory_missing")
    if {item.name for item in target.iterdir() if item.is_dir()} != {
        EVENT_DIRECTORY_NAME
    }:
        raise ValidationError("manual_event_extra_directory")
    unexpected = [item.name for item in event_dir.iterdir() if not item.is_file()]
    unexpected.extend(
        item.name
        for item in event_dir.iterdir()
        if item.is_file() and item.suffix != ".txt"
    )
    if unexpected:
        raise ValidationError(f"manual_event_unexpected_entries:{unexpected}")
    event_files = sorted(event_dir.glob("*.txt"), key=lambda item: item.name)
    label_date = date.fromisoformat(memory_day)
    expected_diary = diary_path.resolve()
    seen_titles: set[str] = set()
    for path in event_files:
        if not path.name.startswith(f"{memory_day}_"):
            raise ValidationError(f"manual_event_filename_date_invalid:{path.name}")
        try:
            content = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise ValidationError(f"manual_event_unreadable:{path.name}") from exc
        type_match = _EDITABLE_EVENT_TYPE.search(content)
        name_match = _EDITABLE_EVENT_NAME.search(content)
        time_match = _EDITABLE_EVENT_TIME.search(content)
        source_match = _EDITABLE_EVENT_SOURCE.search(content)
        if any(
            match is None
            for match in (type_match, name_match, time_match, source_match)
        ):
            raise ValidationError(f"manual_event_fields_invalid:{path.name}")
        if parse_card_type(type_match.group(1).strip()) is None:
            raise ValidationError(f"manual_event_fields_invalid:{path.name}")
        title = name_match.group(1).strip()
        if not title or title in seen_titles:
            raise ValidationError(f"manual_event_title_invalid:{path.name}")
        seen_titles.add(title)
        if parse_memory_date(time_match.group(1)) != label_date:
            raise ValidationError(f"manual_event_time_invalid:{path.name}")
        try:
            source_diary = Path(source_match.group(1).strip()).resolve()
        except (OSError, ValueError) as exc:
            raise ValidationError(f"manual_event_source_invalid:{path.name}") from exc
        if source_diary != expected_diary:
            raise ValidationError(f"manual_event_source_mismatch:{path.name}")
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", content)]
        if len(paragraphs) < 3 or not paragraphs[1] or card_field_value(paragraphs[1], "source") is not None:
            raise ValidationError(f"manual_event_summary_missing:{path.name}")
        # The scene line (v25 cards) is optional: at most one, in the header paragraph, not empty.
        scene_lines = [
            value for line in paragraphs[0].splitlines()
            if (value := card_field_value(line, "scene")) is not None
        ]
        if len(scene_lines) > 1 or any(not value for value in scene_lines):
            raise ValidationError(f"manual_event_scene_invalid:{path.name}")
    return event_files


def _is_empty_v25_day(manifest: dict[str, Any]) -> bool:
    """v25 lets the writer decide that a day has no event worth its own card."""

    return manifest.get("prompt_version") == "v25" and manifest.get("event_count") == 0


def _manifest_is_complete(target: Path, diary_hash: str | None = None) -> bool:
    manifest_path = target / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "published":
            return False
        if diary_hash is not None and manifest.get("diary_sha256") != diary_hash:
            return False
        event_dir = target / EVENT_DIRECTORY_NAME
        if not event_dir.is_dir():
            return False
        if {item.name for item in target.iterdir() if item.is_dir()} != {
            EVENT_DIRECTORY_NAME
        }:
            return False
        expected = manifest.get("event_files")
        if not isinstance(expected, list):
            return False
        if (
            not expected
            and manifest.get("content_origin") != "human_edited"
            and not _is_empty_v25_day(manifest)
        ):
            return False
        actual_files = sorted(event_dir.glob("*.txt"), key=lambda item: item.name)
        if len(actual_files) != len(expected):
            return False
        expected_by_name = {
            item["name"]: item["sha256"]
            for item in expected
            if isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("sha256"), str)
        }
        if set(expected_by_name) != {item.name for item in actual_files}:
            return False
        return all(
            sha256_file(item) == expected_by_name[item.name] for item in actual_files
        )
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError):
        return False


def _verify_event_directory_name(path: Path) -> None:
    if path.name != EVENT_DIRECTORY_NAME:
        raise ValidationError(f"wrong_event_directory_name:{path.name!r}")
    if tuple(ord(character) for character in path.name[:2]) != (0x4E8B, 0x4EF6):
        raise ValidationError("event_directory_unicode_codepoints_invalid")


def _stage_publication(
    staging: Path,
    memory_day: str,
    diary_path: Path,
    normalized: dict[str, Any],
    elapsed_seconds: float,
    generation_metadata: dict[str, Any] | None = None,
    *,
    language="zh",
) -> dict[str, Any]:
    event_dir = staging / EVENT_DIRECTORY_NAME
    event_dir.mkdir(parents=True, exist_ok=False)
    _verify_event_directory_name(event_dir)
    event_files: list[dict[str, str]] = []
    seen_names: set[str] = set()
    child_ids: list[str] = []
    for index, item in enumerate(normalized["memories"], 1):
        filename = f"{memory_day}_{_safe_title(item['title'], language=language)}.txt"
        if filename in seen_names:
            raise ValidationError(f"event_filename_collision:{filename}")
        seen_names.add(filename)
        path = event_dir / filename
        _write_text(path, _render_event(memory_day, item, diary_path, language))
        event_files.append({"name": filename, "sha256": sha256_file(path)})
        child_ids.append(f"{memory_day}_{index}")
    review_path = staging / f"审阅_{memory_day}.md"
    _write_text(
        review_path,
        _render_review(
            memory_day,
            normalized,
            elapsed_seconds,
            diary_path,
            generation_metadata,
        ),
    )
    metadata = generation_metadata or {
        "llm_provider": "ollama_llm",
        "model": "mistral-small3.2:24b",
        "base_url": "",
        "temperature": 0.1,
        "max_output_tokens": 8192,
        "options": {},
    }
    manifest = {
        "status": "published",
        "schema_version": SCHEMA_VERSION,
        "memory_day": memory_day,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "llm_provider": metadata.get("llm_provider", "unknown_provider"),
        "model": metadata.get("model", "unknown_model"),
        "model_quantization": metadata.get("model_quantization"),
        "base_url": metadata.get("base_url", ""),
        "options": metadata.get("options", {}),
        "temperature": metadata.get("temperature"),
        "max_output_tokens": metadata.get("max_output_tokens"),
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": sha256_file(
            localized_prompt_path(SYSTEM_PROMPT_PATH, language)
        ),
        "task_prompt_sha256": sha256_file(
            localized_prompt_path(TASK_PROMPT_PATH, language)
        ),
        "diary_sha256": sha256_file(diary_path),
        "event_count": len(event_files),
        "child_ids": child_ids,
        "event_files": event_files,
        "review_file": {
            "name": review_path.name,
            "sha256": sha256_file(review_path),
        },
    }
    _write_json(staging / MANIFEST_FILENAME, manifest)
    if len(list(event_dir.glob("*.txt"))) != len(normalized["memories"]):
        raise ValidationError("staged_event_count_mismatch")
    return manifest


@contextmanager
def _daily_lock(work_root: Path, memory_day: str) -> Iterator[None]:
    lock_path = work_root / "locks" / f"{memory_day}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    clear_daily_lock(work_root, memory_day)
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RunAlreadyActive(f"worker_already_running:{memory_day}") from exc
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.close(descriptor)
        yield
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _process_is_alive(pid: int, lock_mtime: float) -> bool:
    if os.name == "nt":
        # os.kill(pid, 0) on Windows terminates the process. Wait on a handle instead.
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        filetime_ptr = ctypes.POINTER(wintypes.FILETIME)
        kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [filetime_ptr] * 4
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        # SYNCHRONIZE and PROCESS_QUERY_LIMITED_INFORMATION
        process = kernel32.OpenProcess(0x00101000, False, pid)
        if not process:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no PID
        try:
            if kernel32.WaitForSingleObject(process, 0) == 0:
                return False
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel32.GetProcessTimes(process, *(ctypes.byref(value) for value in times)):
                return True
            created = times[0]
            ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
            created_unix = (ticks - 116444736000000000) / 10_000_000
            # A reused PID may exist after the old process or computer stopped.
            return created_unix <= lock_mtime + 1
        finally:
            kernel32.CloseHandle(process)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if sys.platform == "linux":
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rpartition(") ")[2]
            return not state.startswith("Z ")
        except OSError:
            pass
    return True


def clear_daily_lock(work_root: Path, memory_day: str) -> None:
    """Reap a lock whose registered process has exited."""

    path = work_root / "locks" / f"{memory_day}.lock"
    try:
        original = path.stat()
        owner = re.fullmatch(rb"pid=([1-9]\d{0,9})\s*", path.read_bytes())
        if owner is not None:
            owner_pid = int(owner[1])
            stale = not _process_is_alive(owner_pid, original.st_mtime)
        else:
            stale = time.time() - original.st_mtime > 12 * 3600
        if stale:
            current = path.stat()
            if os.path.samestat(original, current) and original.st_mtime_ns == current.st_mtime_ns:
                path.unlink()
    except FileNotFoundError:
        pass


def worker_staging_path(events_root: Path, day: str, gate: Path | None) -> Path:
    run_id = gate.stem if gate is not None else uuid.uuid4().hex
    return events_root / ".child_event_staging" / f"{day}_{run_id}"


def worker_pid_path(result_path: Path, role: str) -> Path:
    return result_path.with_suffix(f".{role}.pid")


def _live_recorded_workers(pid_paths: tuple[Path, ...]) -> list[int]:
    pids = []
    for path in pid_paths:
        try:
            observed_at = path.stat().st_mtime
            value = path.read_text(encoding="ascii")
        except FileNotFoundError:
            continue
        if value.isascii() and value.isdecimal():
            pid = int(value)
            if pid > 0 and _process_is_alive(pid, observed_at):
                pids.append(pid)
    return pids


def _kill_windows_tree(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        timeout=5,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def terminate_worker_tree(
    process: subprocess.Popen, pid_paths: tuple[Path, ...], *, entire_group: bool = False
) -> None:
    """Stop the workers and verify the actual writer, including venv children."""
    if os.name == "nt":
        if process.poll() is None:
            _kill_windows_tree(process.pid)
        # A shim can exit before taskkill discovers its descendants. The workers
        # record their own identities before they can acquire a lock or call Ollama.
        for pid in _live_recorded_workers(pid_paths):
            _kill_windows_tree(pid)
    elif entire_group:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.kill()

    process.wait(timeout=5)
    deadline = time.monotonic() + 3
    while remaining := _live_recorded_workers(pid_paths):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"child_event_workers_still_alive:{remaining}")
        time.sleep(0.05)


def cleanup_interrupted_worker(
    history: Path,
    work: Path,
    day: str,
    gate: Path,
    settings: DailyChildEventGenerationConfig,
    *,
    hints_only: bool = False,
    online_only: bool = False,
) -> None:
    """Release resources after the actual writer has exited."""
    try:
        if not online_only and settings.llm_provider == "ollama_llm":
            _try_unload_ollama(settings)
    finally:
        clear_daily_lock(work, f"flash_hints-{day}" if hints_only else day)
        staging = worker_staging_path(history / "events" / "child_events", day, gate)
        if staging.exists():
            shutil.rmtree(staging)
        try:
            staging.parent.rmdir()
        except OSError:
            pass


def _publish_staged_date(staging: Path, target: Path, gate: Path | None) -> None:
    if gate is not None and not claim_publication_gate(gate):
        raise WorkerInterrupted("worker_stopped_before_publication")
    staging.rename(target)


Generator = Callable[[str, str, str, Path], str]


def _coerce_generation_result(
    value: str | DailyChildEventGenerationResult,
) -> DailyChildEventGenerationResult:
    if isinstance(value, DailyChildEventGenerationResult):
        return value
    if isinstance(value, str):
        return DailyChildEventGenerationResult(
            text=value,
            metadata={
                "llm_provider": "custom_generator",
                "model": "custom_generator",
                "base_url": "",
                "temperature": None,
                "max_output_tokens": None,
                "options": {},
            },
        )
    raise ChildEventError("generator_return_type_invalid")


def daily_child_event_publication_status(
    memory_day: str,
    history_root: str | Path | None = None,
) -> str:
    """Classify an existing publication without starting the local model."""

    date.fromisoformat(memory_day)
    history = resolve_character_history_root(history_root).resolve()
    target = history / "events" / "child_events" / memory_day
    if not target.exists():
        return "missing"
    if not target.is_dir():
        return "invalid"
    manifest = _read_publication_manifest(target)
    if manifest is None or manifest.get("status") != "published":
        return "invalid"
    diary_path = history / "diaries" / f"diary_{memory_day}.txt"
    if not diary_path.is_file() or diary_path.stat().st_size == 0:
        return "stale"
    if manifest.get("diary_sha256") != sha256_file(diary_path):
        return "stale"
    if _manifest_is_complete(target):
        return "current"
    try:
        _validate_manual_event_files(target, memory_day, diary_path)
    except (OSError, ValidationError):
        return "invalid"
    return "modified"


def accept_manual_child_event_edits(
    memory_day: str,
    history_root: str | Path | None = None,
) -> dict[str, Any]:
    """Rebind valid human edits without invoking or replaying the model."""

    date.fromisoformat(memory_day)
    history = resolve_character_history_root(history_root).resolve()
    target = history / "events" / "child_events" / memory_day
    manifest = _read_publication_manifest(target)
    if manifest is None or manifest.get("status") != "published":
        raise ValidationError("manual_event_manifest_invalid")
    diary_path = history / "diaries" / f"diary_{memory_day}.txt"
    if not diary_path.is_file() or not diary_path.stat().st_size:
        raise ValidationError("manual_event_source_diary_missing")
    diary_hash = sha256_file(diary_path)
    if manifest.get("diary_sha256") != diary_hash:
        raise ValidationError("manual_event_source_diary_changed")
    event_files = _validate_manual_event_files(target, memory_day, diary_path)
    previous_files = manifest.get("event_files")
    if "generated_event_files" not in manifest and isinstance(previous_files, list):
        manifest["generated_event_files"] = previous_files
    manifest["event_count"] = len(event_files)
    manifest["child_ids"] = [
        f"{memory_day}_{index}" for index in range(1, len(event_files) + 1)
    ]
    manifest["event_files"] = [
        {"name": path.name, "sha256": sha256_file(path)} for path in event_files
    ]
    manifest["content_origin"] = "human_edited"
    manifest["human_edited_at"] = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    manifest["manual_revision"] = int(manifest.get("manual_revision") or 0) + 1
    _write_json(target / MANIFEST_FILENAME, manifest)
    if not _manifest_is_complete(target, diary_hash):
        raise ValidationError("manual_event_manifest_rebind_failed")
    return manifest


def is_daily_child_event_published(
    memory_day: str,
    history_root: str | Path | None = None,
) -> bool:
    """Return whether this diary revision already has a complete publication."""

    return daily_child_event_publication_status(memory_day, history_root) == "current"


def run_daily_child_event(
    memory_day: str,
    history_root: str | Path | None = None,
    work_root: str | Path | None = None,
    generator: Generator | None = None,
    generation_settings: DailyChildEventGenerationConfig | None = None,
    *,
    publication_gate: Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate yesterday's events and atomically publish one complete date."""

    date.fromisoformat(memory_day)
    history = resolve_character_history_root(history_root).resolve()
    work = default_work_root(work_root).resolve()
    diary_path = history / "diaries" / f"diary_{memory_day}.txt"
    if not diary_path.is_file() or diary_path.stat().st_size == 0:
        raise ChildEventError(f"diary_missing_or_empty:{diary_path}")
    diary_hash = sha256_file(diary_path)
    events_root = history / "events" / "child_events"
    target = events_root / memory_day
    if target.exists():
        if _manifest_is_complete(target, diary_hash):
            return {"status": "already_published", "memory_day": memory_day}
        raise PublicationConflict(f"existing_date_without_valid_manifest:{target}")

    with _daily_lock(work, memory_day):
        if target.exists():
            if _manifest_is_complete(target, diary_hash):
                return {"status": "already_published", "memory_day": memory_day}
            raise PublicationConflict(f"existing_date_without_valid_manifest:{target}")
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        run_dir = work / "runs" / memory_day / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        log_path = run_dir / "run.log"
        settings = generation_settings or default_daily_child_event_settings()
        if not settings.enabled:
            _append_log(log_path, "SKIPPED daily_child_event_generation=disabled")
            return {"status": "disabled", "memory_day": memory_day}
        _append_log(
            log_path,
            "START "
            f"memory_day={memory_day} llm_provider={settings.llm_provider} "
            f"model={settings.model}",
        )
        language = reply_language_from_conf(config_path)
        started = time.monotonic()
        try:
            if settings.prompt_version == "v24":
                from .child_event_v24 import stage_v24, writer_settings

                staging = worker_staging_path(events_root, memory_day, publication_gate)
                staging.mkdir(parents=True, exist_ok=False)
                try:
                    manifest = stage_v24(memory_day, history, staging, run_dir,
                                         writer_settings(settings, config_path), generator,
                                         **({"language": language} if language != "zh" else {}))
                    if target.exists():
                        raise PublicationConflict("date_appeared_during_run")
                    _publish_staged_date(staging, target, publication_gate)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
                if not _manifest_is_complete(target, diary_hash):
                    raise ValidationError("post_publish_verification_failed")
                _append_log(log_path, f"PUBLISHED v24 events={manifest['event_count']}")
                return {"status": "published", "memory_day": memory_day,
                        "event_count": manifest["event_count"], "target": str(target),
                        "run_dir": str(run_dir)}
            if settings.prompt_version == "v25":
                from .child_event_v25 import stage_v25, writer_settings

                staging = worker_staging_path(events_root, memory_day, publication_gate)
                staging.mkdir(parents=True, exist_ok=False)
                try:
                    manifest = stage_v25(
                        memory_day,
                        history,
                        staging,
                        run_dir,
                        writer_settings(settings, config_path),
                        generator,
                        fields_first=settings.fields_first,
                        language=language,
                    )
                    if target.exists():
                        raise PublicationConflict("date_appeared_during_run")
                    _publish_staged_date(staging, target, publication_gate)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
                    try:
                        staging.parent.rmdir()
                    except OSError:
                        pass
                if not _manifest_is_complete(target, diary_hash):
                    raise ValidationError("post_publish_verification_failed")
                _append_log(log_path, f"PUBLISHED v25 events={manifest['event_count']}")
                return {
                    "status": "published",
                    "memory_day": memory_day,
                    "event_count": manifest["event_count"],
                    "target": str(target),
                    "run_dir": str(run_dir),
                }
            diary_text = diary_path.read_text(encoding="utf-8")
            system_prompt, task_prompt = _load_prompts(memory_day, diary_text, language)
            if generator is None:
                from .child_event_v24 import writer_settings

                settings = writer_settings(settings, config_path)

            def generate(feedback, directory):
                directory.mkdir(parents=True, exist_ok=True)
                task = task_prompt + ("\n\n" + feedback if feedback else "")
                if generator is not None:
                    return _coerce_generation_result(generator(memory_day, system_prompt, task, directory))
                return generate_with_provider(
                    memory_day, system_prompt, task, directory, settings,
                    event_json_schema(memory_day, language=language),
                    **({"think": settings.think} if settings.llm_provider != "ollama_llm" else {}),
                )

            generation_result = generate("", run_dir)
            response_text = generation_result.text
            elapsed = time.monotonic() - started
            if not (run_dir / "response.txt").exists():
                _write_text(run_dir / "response.txt", response_text)
            normalized = validate_model_response(
                response_text, memory_day, language=language,
                allow_json_object_echo=language in {"en", "ja"},
            )
            normalized = _v23_japanese_review(normalized, memory_day, history, language, generate, run_dir)
            _write_json(run_dir / "normalized_result.json", normalized)
            staging = worker_staging_path(events_root, memory_day, publication_gate)
            staging.mkdir(parents=True, exist_ok=False)
            try:
                manifest = _stage_publication(
                    staging,
                    memory_day,
                    diary_path,
                    normalized,
                    elapsed,
                    generation_result.metadata,
                    language=language,
                )
                events_root.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise PublicationConflict(f"date_appeared_during_run:{target}")
                _publish_staged_date(staging, target, publication_gate)
            except Exception:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            finally:
                try:
                    staging.parent.rmdir()
                except OSError:
                    pass
            if not _manifest_is_complete(target, diary_hash):
                raise ValidationError("post_publish_verification_failed")
            _append_log(
                log_path,
                f"PUBLISHED memory_day={memory_day} events={manifest['event_count']}",
            )
            return {
                "status": "published",
                "memory_day": memory_day,
                "event_count": manifest["event_count"],
                "target": str(target),
                "run_dir": str(run_dir),
            }
        except WorkerInterrupted:
            _append_log(log_path, "INTERRUPTED before publication")
            raise
        except Exception as exc:
            _append_log(log_path, f"FAILED {type(exc).__name__}:{exc}")
            raise


def _worker_command(
    day: str,
    history: Path,
    work: Path,
    config: str | Path,
    result_path: Path,
    publication_gate: Path,
    *,
    hints_only: bool = False,
    online_only: bool = False,
    backfill_card: str | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-B",
        "-m",
        "src.open_llm_vtuber.memory.daily_child_events",
        "--date",
        day,
        "--history-root",
        str(history),
        "--work-root",
        str(work),
        "--config-path",
        str(config),
        "--result-path",
        str(result_path),
        "--publication-gate",
        str(publication_gate),
    ]
    if hints_only:
        command.append("--hints-only")
    if online_only:
        command.append("--online-only")
    if backfill_card is not None:
        command.append(f"--backfill-card={backfill_card}")
    return command


def _supervise_writer(
    arguments: argparse.Namespace,
    history: Path,
    work: Path,
    settings: DailyChildEventGenerationConfig,
) -> int:
    """Watch the backend from the worker tree, even during a blocking model call."""
    day = arguments.date
    result_path = Path(arguments.result_path)
    gate = arguments.publication_gate
    hints_only = getattr(arguments, "hints_only", False)
    online_only = getattr(arguments, "online_only", False)
    worker_pid_path(result_path, "supervisor").write_text(
        str(os.getpid()), encoding="ascii"
    )
    writer_pid = worker_pid_path(result_path, "writer")

    def parent_alive() -> bool:
        return _process_is_alive(arguments.parent_pid, arguments.parent_observed_at)

    if parent_alive():
        command = _worker_command(
            day, history, work, arguments.config_path, result_path, gate,
            hints_only=hints_only, online_only=online_only,
            **({"backfill_card": arguments.backfill_card}
               if getattr(arguments, "backfill_card", None) is not None else {}),
        )
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        while parent_alive():
            try:
                return process.wait(timeout=PARENT_WATCH_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        if process.poll() is not None:
            return process.wait()
        if not claim_publication_gate(gate, cancel=True) and not cancellation_claimed(
            gate
        ):
            # Publication won the gate. Leave validation and the result to the writer.
            return process.wait()
        terminate_worker_tree(process, (writer_pid,))
        cleanup_interrupted_worker(
            history, work, day, gate, settings, hints_only=hints_only,
            **({"online_only": True} if online_only else {}),
        )
        gate.unlink(missing_ok=True)

    _write_json(
        result_path,
        {"status": "interrupted", "memory_day": day, "message": "backend_exited"},
    )
    logger.info("[每日子事件] 后台已退出，{} 整理中断", day)
    return 0


def launch_daily_child_event_worker(
    memory_day: date,
    history_root: str | Path | None = None,
    work_root: str | Path | None = None,
    config_path: str | Path | None = None,
    *,
    hints_only: bool = False,
    online_only: bool = False,
    backfill_card: str | None = None,
) -> ChildEventWorkerLaunch:
    """Start the daily worker without blocking backend startup."""

    repository_root = Path(__file__).resolve().parents[3]
    config = default_config_path() if config_path is None else Path(config_path)
    history = resolve_character_history_root(history_root).resolve()
    work = default_work_root(work_root).resolve()
    launcher_log = work / "launcher.log"
    launcher_log.parent.mkdir(parents=True, exist_ok=True)
    result_path = (
        work
        / "worker_results"
        / memory_day.isoformat()
        / (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + f"_{uuid.uuid4().hex[:10]}.json"
        )
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    publication_gate = result_path.with_suffix(".publish")
    command = _worker_command(
        memory_day.isoformat(), history, work, config.resolve(), result_path, publication_gate,
        hints_only=hints_only, online_only=online_only,
        **({"backfill_card": backfill_card} if backfill_card is not None else {}),
    )
    command += [
        "--parent-pid", str(os.getpid()), "--parent-observed-at", str(time.time())
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with launcher_log.open("ab") as output:
        process = subprocess.Popen(
            command,
            cwd=repository_root,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            start_new_session=os.name != "nt",
        )
    return ChildEventWorkerLaunch(
        process=process,
        memory_day=memory_day.isoformat(),
        result_path=result_path,
        publication_gate=publication_gate,
        hints_only=hints_only,
    )


def audit_mojibake_directories(
    events_root: str | Path, *, remove_exact_duplicates: bool = False
) -> dict[str, Any]:
    """Find mojibake directories and optionally delete only exact duplicates."""

    root = Path(events_root).resolve()
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        raise ChildEventError(f"events_root_missing:{root}")
    for day_dir in sorted(root.iterdir(), key=lambda item: item.name):
        if not day_dir.is_dir() or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_dir.name):
            continue
        bad = day_dir / MOJIBAKE_EVENT_DIRECTORY_NAME
        if not bad.exists():
            continue
        good = day_dir / EVENT_DIRECTORY_NAME
        record: dict[str, Any] = {
            "memory_day": day_dir.name,
            "mojibake_path": str(bad),
            "status": "not_exact_duplicate",
        }
        if not bad.is_dir() or not good.is_dir():
            record["reason"] = "normal_or_mojibake_path_is_not_directory"
            records.append(record)
            continue
        if any(item.is_dir() for item in bad.iterdir()):
            record["reason"] = "mojibake_directory_contains_subdirectory"
            records.append(record)
            continue
        bad_files = sorted(
            (item for item in bad.iterdir() if item.is_file()),
            key=lambda item: item.name,
        )
        good_files = sorted(
            (item for item in good.iterdir() if item.is_file()),
            key=lambda item: item.name,
        )
        if {item.name for item in bad_files} != {item.name for item in good_files}:
            record["reason"] = "filename_sets_differ"
            records.append(record)
            continue
        differing = [
            item.name
            for item in bad_files
            if sha256_file(item) != sha256_file(good / item.name)
        ]
        if differing:
            record["reason"] = "file_hashes_differ"
            record["differing_files"] = differing
            records.append(record)
            continue
        record["file_count"] = len(bad_files)
        record["status"] = "exact_duplicate"
        if remove_exact_duplicates:
            resolved_bad = bad.resolve()
            if (
                resolved_bad.parent != day_dir.resolve()
                or resolved_bad.name != MOJIBAKE_EVENT_DIRECTORY_NAME
            ):
                raise ChildEventError(f"unsafe_delete_target:{resolved_bad}")
            for item in bad_files:
                item.unlink()
            bad.rmdir()
            record["status"] = "removed_exact_duplicate"
        records.append(record)
    return {
        "events_root": str(root),
        "remove_exact_duplicates": remove_exact_duplicates,
        "directories_found": len(records),
        "files_in_exact_duplicates": sum(
            int(item.get("file_count", 0)) for item in records
        ),
        "records": records,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Daily configured-LLM child-event worker"
    )
    parser.add_argument("--history-root")
    parser.add_argument("--work-root")
    parser.add_argument("--config-path")
    parser.add_argument("--result-path")
    parser.add_argument("--publication-gate", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--parent-observed-at", type=float)
    parser.add_argument("--hints-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backfill-card", help=argparse.SUPPRESS)
    parser.add_argument("--online-only", action="store_true", help=argparse.SUPPRESS)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--date")
    group.add_argument("--audit-mojibake", action="store_true")
    group.add_argument("--remove-mojibake-duplicates", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    from .memory_status_report import add_failure_details

    parser = _build_parser()
    arguments = parser.parse_args(argv)
    if arguments.backfill_card is not None and not (
        arguments.date and arguments.hints_only and arguments.result_path
        and arguments.publication_gate and arguments.config_path
    ):
        parser.error("backfill requires a dated hints worker and its config, result and gate")
    history = resolve_character_history_root(arguments.history_root)
    work = default_work_root(arguments.work_root)
    result_path = Path(arguments.result_path) if arguments.result_path else None
    try:
        if arguments.date:
            settings = load_daily_child_event_settings(arguments.config_path)
            if not settings.enabled:
                result = {
                    "status": "disabled",
                    "memory_day": arguments.date,
                }
            elif arguments.parent_pid is not None:
                if not (
                    result_path and arguments.publication_gate
                    and arguments.parent_observed_at and arguments.config_path
                ):
                    raise ValueError("supervised worker arguments missing")
                return _supervise_writer(arguments, history, work, settings)
            else:
                if result_path is not None and arguments.publication_gate is not None:
                    worker_pid_path(result_path, "writer").write_text(
                        str(os.getpid()), encoding="ascii"
                    )
                with online_writer_only(arguments.online_only):
                    if arguments.online_only:
                        from .child_event_v24 import writer_settings

                        check_writer_route(writer_settings(settings, arguments.config_path))
                    if arguments.hints_only and arguments.backfill_card is not None:
                        from .flash_hint_backfill_worker import run_backfill_card

                        result = run_backfill_card(
                            arguments.date, arguments.backfill_card, history, work,
                            settings, arguments.config_path, arguments.publication_gate,
                            result_path, online=arguments.online_only,
                        )
                    elif arguments.hints_only:
                        from .flash_hint_generation import run_nightly_hints

                        result = run_nightly_hints(
                            arguments.date, history, work, settings,
                            arguments.config_path, arguments.publication_gate,
                        )
                    else:
                        result = run_daily_child_event(
                            arguments.date,
                            history,
                            work,
                            generation_settings=settings,
                            publication_gate=arguments.publication_gate,
                            config_path=arguments.config_path,
                        )
        else:
            result = audit_mojibake_directories(
                history / "events" / "child_events",
                remove_exact_duplicates=arguments.remove_mojibake_duplicates,
            )
            audit_dir = work / "directory_audits"
            audit_dir.mkdir(parents=True, exist_ok=True)
            mode = "remove" if arguments.remove_mojibake_duplicates else "audit"
            audit_path = audit_dir / (
                datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{mode}.json"
            )
            _write_json(audit_path, result)
            result["audit_path"] = str(audit_path)
        if result_path is not None:
            _write_json(result_path, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RunAlreadyActive, WorkerInterrupted) as exc:
        result = {
            "status": "interrupted" if isinstance(exc, WorkerInterrupted) else "already_running",
            "memory_day": arguments.date,
            "message": str(exc),
        }
        if result_path is not None:
            _write_json(result_path, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        result = {
            "status": "failed",
            "memory_day": arguments.date,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        add_failure_details("events", result, exc)
        if result_path is not None:
            try:
                _write_json(result_path, result)
            except Exception as result_exc:
                print(
                    "FAILED writing worker result: "
                    f"{type(result_exc).__name__}: {result_exc}",
                    file=sys.stderr,
                )
        print(f"FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
