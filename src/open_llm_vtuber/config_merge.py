"""Merge ``conf.yaml`` files for upgrades and for imports from older versions.

Two jobs share the same comment-preserving splicing:

* :func:`fill_missing_settings_file` adds settings that a newer release
  introduced to an existing zero-install ``conf.yaml`` (MON-268) and removes
  retired settings where their lines can be removed safely.
* :func:`carry_old_settings` picks the user's own choices out of a 1.x, 2.x or
  3.0 source folder, and :func:`apply_changes` writes them into the current
  release's ``conf.yaml`` (MON-276).

Every written result is parsed again and compared with the expected data, so a
splicing mistake raises instead of reaching the user's file.
"""

from __future__ import annotations

import codecs
import copy
import hashlib
import ipaddress
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.nodes import MappingNode, ScalarNode, SequenceNode

DEFAULTS_FILE = Path(__file__).with_name("legacy_defaults.json")

CHARACTER = ("character_config",)
AGENT = (*CHARACTER, "agent_config")
AGENT_SETTINGS = (*AGENT, "agent_settings")
BASIC_AGENT = (*AGENT_SETTINGS, "basic_memory_agent")
LLM_CONFIGS = (*AGENT, "llm_configs")
DEEPSEEK_KEY = (*LLM_CONFIGS, "deepseek_llm", "llm_api_key")
BOCHA_KEY = (*BASIC_AGENT, "bocha_api_key")
MEDIA = (*AGENT, "media_analysis")
_MEDIA_KEY = (*MEDIA, "api_key")
WATCH = (*AGENT, "watch_together")
RETIRED_WATCH_FIELDS = frozenset({"perception_model", "perception_fallback_model", "enabled"})
EMOTION_REFERENCES = (*CHARACTER, "tts_config", "gpt_sovits_tts", "emotion_references")
ANGRY_REFERENCE = (*EMOTION_REFERENCES, "angry")
OLD_ANGRY_REFERENCE = {
    "ref_audio_path": "assets/rinne-voice-v2/angry.wav",
    "prompt_lang": "ja",
    "prompt_text": "士道、私怒ってるからね。急に走って逃げて……",
}
NEW_ANGRY_REFERENCE = {
    "ref_audio_path": "assets/rinne-voice-v2/angry_v2.wav",
    "aux_ref_audio_paths": ["assets/rinne-voice-v2/default.wav"],
    "prompt_lang": "ja",
    "prompt_text": "もう、それは、士道が私を女の子扱いしてくれてなかっただけでしょ？",
}

# Blocks that describe one online service: a filled-in key keeps its own
# connection settings instead of picking up another release's defaults.
SERVICE_BLOCKS = (
    (*LLM_CONFIGS, "*"),
    MEDIA,
    (*AGENT_SETTINGS, "hume_ai_agent"),
    (*CHARACTER, "daily_child_event_generation"),
    (*CHARACTER, "tts_preprocessor_config", "translator_config", "*"),
    (*CHARACTER, "asr_config", "*"),
    (*CHARACTER, "tts_config", "*"),
    ("live_config", "bilibili_live"),
)
CONNECTION_FIELDS = frozenset(
    {
        "llm_provider",
        "base_url",
        "api_url",
        "url",
        "endpoint",
        "model",
        "model_name",
        "region",
        "app_id",
        "group_id",
        "organization_id",
        "project_id",
        "secret_id",
        "proxy_url",
        "temperature",
    }
)
KEY_FIELD = re.compile(
    r"(?i)(api_?key|secret_?key|secret_?id|access_?key|subscription_?key"
    r"|token|password|secret|authorization|sessdata)$"
)
# Fields a user may have added by hand to a block the release ships.
OPTIONAL_FIELDS = frozenset({"proxy_url", "organization_id", "project_id"})
LOCAL_PROVIDERS = frozenset(
    {"ollama_llm", "lmstudio_llm", "llama_cpp_llm", "stateless_llm_with_template"}
)
IDENTITY_FIELDS = (
    "persona_prompt",
    "character_name",
    "human_name",
    "conf_name",
    "conf_uid",
    "avatar",
    "live2d_model_name",
)
MEMORY_SWITCH_ROOTS = (
    (*CHARACTER, "daily_child_event_generation"),
    (*CHARACTER, "layer2_memory_generation"),
    (*CHARACTER, "diary_generation"),
    (*BASIC_AGENT, "long_term_memory_retrieval"),
    (*BASIC_AGENT, "scene_memory_enabled"),
    (*BASIC_AGENT, "scene_card_enabled"),
    (*BASIC_AGENT, "own_calendar_enabled"),
    (*BASIC_AGENT, "relay_companion_tone_enabled"),
    (*BASIC_AGENT, "response_reminder_enabled"),
)
ENV_REFERENCE = re.compile(r"\$\{(\w+)\}")
PLACEHOLDERS = ("replace-with-", "your-provider.example")


class ConfigMergeError(Exception):
    """Carry a short category; never the contents of a configuration file."""


# -- Reading and writing text -------------------------------------------------


def decode_config(raw: bytes, *, preserve_newlines: bool = False) -> tuple[str, bytes, str]:
    """Return text with ``\\n`` line endings, plus the BOM and newline to restore."""

    bom = codecs.BOM_UTF8 if raw.startswith(codecs.BOM_UTF8) else b""
    try:
        text = raw[len(bom) :].decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigMergeError("not_utf8") from None
    newline = "\r\n" if "\r\n" in text else "\n"
    return (text if preserve_newlines else text.replace("\r\n", "\n")), bom, newline


def encode_config(text: str, bom: bytes = b"", newline: str = "\n") -> bytes:
    return bom + text.replace("\n", newline).encode("utf-8")


def load_plain(text: str) -> Any:
    """Parse the way the backend does, but keep ``${NAME}`` references as text."""

    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        raise ConfigMergeError("invalid_yaml") from None


def backup_config(config_path: Path, raw: bytes, label: str) -> Path:
    """Keep the previous bytes in ``conf_backups`` without overwriting any."""

    folder = config_path.parent / "conf_backups"
    folder.mkdir(exist_ok=True)
    name = f"conf.{label}-{datetime.now():%Y%m%d-%H%M%S}"
    number = 0
    while True:
        backup = folder / (name + (f"-{number}" if number else "") + ".yaml")
        try:
            with backup.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            return backup
        except FileExistsError:
            number += 1


def write_atomic(path: Path, data: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(
        prefix=".conf-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(11):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 10:
                    raise
                time.sleep(0.2)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# -- Splicing ------------------------------------------------------------------


def _compose(text: str) -> Any:
    try:
        return YAML(typ="rt").compose(text)
    except Exception:
        raise ConfigMergeError("invalid_yaml") from None


def _lookup(node: Any, key: str) -> tuple[Any, Any] | None:
    if not isinstance(node, MappingNode):
        return None
    found = None
    for key_node, value_node in node.value:
        if key_node.value == key:
            found = (key_node, value_node)  # a later duplicate wins, as in YAML
    return found


def _extendable(node: Any) -> bool:
    return (
        isinstance(node, MappingNode)
        and not node.flow_style
        and not node.anchor
        and bool(node.value)
        and not any(key.value == "<<" for key, _ in node.value)
    )


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _insert_position(text: str, node: Any, indent: int) -> int:
    """The end of a block mapping, before blank lines and outer comments."""

    end = node.end_mark
    position = end.index if end.index == len(text) else end.index - end.column
    while position > 0:
        line_end = position - 1 if text[position - 1] == "\n" else position
        start = text.rfind("\n", 0, line_end) + 1
        stripped = text[start:line_end].removesuffix("\r").lstrip(" ")
        if stripped and not (
            stripped.startswith("#") and _indent_of(text[start:line_end]) < indent
        ):
            break
        position = start
    return position


def _block_lines(lines: list[str], key_node: Any) -> list[str]:
    """The source lines of one key, including the comments right above it."""

    start = key_node.start_mark.line
    column = key_node.start_mark.column
    first = start
    while (
        first > 0
        and lines[first - 1].lstrip().startswith("#")
        and _indent_of(lines[first - 1]) <= column
    ):
        first -= 1
    end = start + 1
    while end < len(lines):
        stripped = lines[end].strip()
        if not stripped or stripped.startswith("#") or _indent_of(lines[end]) > column:
            end += 1
        elif _indent_of(lines[end]) == column and (
            stripped == "-" or stripped.startswith("- ")
        ):
            end += 1  # a sequence written at its key's column
        else:
            break
    while end > start + 1:
        stripped = lines[end - 1].strip()
        if stripped and not (
            stripped.startswith("#") and _indent_of(lines[end - 1]) <= column
        ):
            break
        end -= 1
    return lines[first:end]


def _reindent(lines: Iterable[str], delta: int) -> list[str]:
    result = []
    for line in lines:
        if not line.strip():
            result.append("")
        elif delta >= 0:
            result.append(" " * delta + line)
        else:
            result.append(line[min(-delta, _indent_of(line)) :])
    return result


def _insert(text: str, position: int, addition: str, *, newline: str = "\n") -> str:
    if position and text[position - 1] != "\n":
        addition = newline + addition
    return text[:position] + addition + text[position:]


def _drop_retired_watch_settings(text: str) -> str:
    """Remove standalone legacy lines where the rest of the file can stay intact."""

    node = _compose(text)
    for part in WATCH:
        # The composer resolves aliases to the anchored node itself. Never splice
        # through an anchored ancestor, since other paths may share its text.
        if isinstance(node, MappingNode) and node.anchor:
            return text
        found = _lookup(node, part)
        if found is None:
            return text
        node = found[1]
    if not _extendable(node):
        return text

    lines = text.splitlines(keepends=True)
    removed = set()
    for key, value in node.value:
        if key.value not in RETIRED_WATCH_FIELDS or not isinstance(value, ScalarNode):
            continue
        line = key.start_mark.line
        if value.style not in ("|", ">") and value.end_mark.line == line:
            removed.add(line)
    if not removed:
        return text

    if len(removed) == len(node.value):
        # Keep a valid empty mapping if the old block held only retired settings.
        header = found[0]
        line = header.end_mark.line
        column = lines[line].find(":", header.end_mark.column) + 1
        if column <= 0 or lines[line][column:].lstrip(" \t").startswith(("&", "*", "!", "?")):
            return text
        lines[line] = lines[line][:column] + " {}" + lines[line][column:]
    updated = "".join(line for index, line in enumerate(lines) if index not in removed)
    expected = load_plain(text)
    watch = _get(expected, WATCH)
    for field in RETIRED_WATCH_FIELDS:
        watch.pop(field, None)
    # Aliases, duplicate keys or unusual YAML layouts may depend on these lines.
    # In those cases the backend can already ignore the retired values.
    try:
        return updated if load_plain(updated) == expected else text
    except ConfigMergeError:
        return text


def fill_missing_settings(
    user_text: str, factory_text: str, *, newline: str = "\n"
) -> tuple[str, list[str]]:
    """Copy keys that exist only in the factory config, with their comments.

    The user's existing line endings stay in place. Only inserted lines use
    the supplied newline. Existing values stay as written except retired watch settings.
    """

    user_text = _drop_retired_watch_settings(user_text)
    user_root = _compose(user_text)
    factory_text = _drop_retired_watch_settings(factory_text)
    factory_root = _compose(factory_text)
    if not isinstance(user_root, MappingNode):
        raise ConfigMergeError("not_a_mapping")
    factory_lines = factory_text.splitlines()
    insertions: dict[int, list[tuple[int, int, str]]] = {}
    added: list[tuple[str, ...]] = []
    expected = load_plain(user_text)
    media_key = _get(expected, _MEDIA_KEY)

    def walk(factory_node: Any, user_node: Any, path: tuple[str, ...]) -> None:
        if not _extendable(user_node) or factory_node.flow_style:
            return
        indent = user_node.value[0][0].start_mark.column
        for key_node, value_node in factory_node.value:
            if path == WATCH and key_node.value in RETIRED_WATCH_FIELDS:
                continue
            found = _lookup(user_node, key_node.value)
            if found is None:
                if path == MEDIA and key_node.value == "base_url" and media_key not in (MISSING, None, ""):
                    # A factory address cannot establish where an existing key belongs.
                    continue
                block = _reindent(
                    _block_lines(factory_lines, key_node),
                    indent - key_node.start_mark.column,
                )
                position = _insert_position(user_text, user_node, indent)
                insertions.setdefault(position, []).append(
                    (-indent, len(added), newline.join(block) + newline)
                )
                added.append((*path, key_node.value))
            elif isinstance(value_node, MappingNode) and path != EMOTION_REFERENCES:
                walk(value_node, found[1], (*path, key_node.value))

    walk(factory_root, user_root, ())
    text = user_text
    for position in sorted(insertions, reverse=True):
        # Deeper blocks go first so they stay inside their own mapping.
        addition = "".join(block for _, _, block in sorted(insertions[position]))
        text = _insert(text, position, addition, newline=newline)
    if added:
        factory = load_plain(factory_text)
        for path in added:
            _set_data(expected, path, copy.deepcopy(_get(factory, path)))
        if load_plain(text) != expected:
            raise ConfigMergeError("verification_failed")
    return text, [".".join(path) for path in added]


def fill_missing_settings_file(
    config_path: str | Path, factory_path: str | Path
) -> list[str]:
    """Merge the factory into the user config, after backing up any changes."""

    config_path, factory_path = Path(config_path), Path(factory_path)
    if config_path.resolve() == factory_path.resolve():
        return []
    raw = config_path.read_bytes()
    text, bom, newline = decode_config(raw, preserve_newlines=True)
    factory = decode_config(factory_path.read_bytes())[0]
    merged, added = fill_missing_settings(text, factory, newline=newline)
    if merged != text:
        updated = bom + merged.encode("utf-8")
        label = "before-new-settings" if added else "before-watch-settings-cleanup"
        backup_config(config_path, raw, label)
        write_atomic(config_path, updated)
    return added


# Shipped as the user's name up to 3.0.1; it is saved as the speaker in chat history.
OLD_USER_NAME = "human"
USER_NAME = "用户"


def rename_default_user_file(config_path: str | Path, factory_path: str | Path) -> bool:
    """Replace the old shipped user name, after backing the file up.

    Only that exact value changes: a name the user chose stays.
    """

    config_path, factory_path = Path(config_path), Path(factory_path)
    if config_path.resolve() == factory_path.resolve():
        return False
    raw = config_path.read_bytes()
    text, bom, newline = decode_config(raw)
    path = (*CHARACTER, "human_name")
    if _get(load_plain(text), path) != OLD_USER_NAME:
        return False
    renamed = apply_changes(text, [Change(path, USER_NAME, "default_name")])
    backup_config(config_path, raw, "before-user-name")
    write_atomic(config_path, encode_config(renamed, bom, newline))
    return True


_RELAY = (*LLM_CONFIGS, "openai_compatible_llm")
_OLD_RELAY_URL = "https://apinebula.ai/v1"
_OLD_RELAY_MODEL = "claude-opus-4-6"
_OLD_GEMINI_URL = "https://apinebula.ai"
_OFFICIAL_GEMINI_URL = "https://generativelanguage.googleapis.com"


def old_client_endpoint_changes(config_path: str | Path, text: str) -> list[Change]:
    """Plan the removal of shipped relay defaults from a client data folder."""
    from .memory.memory_llm_fallback import may_send_request
    from .video_analysis import resolve_gemini_connection

    config_path = Path(config_path)
    if (config_path.parent / "run_server.py").exists():
        return []
    data = load_plain(text)
    changes = []
    relay_url = (*_RELAY, "base_url")
    if _get(data, relay_url) == _OLD_RELAY_URL and not may_send_request(
        _OLD_RELAY_URL, _get(data, (*_RELAY, "llm_api_key"))
    ):
        changes.append(Change(relay_url, "", "old_client_default"))
        relay_model = (*_RELAY, "model")
        if _get(data, relay_model) == _OLD_RELAY_MODEL:
            changes.append(Change(relay_model, "", "old_client_default"))
    path = (*MEDIA, "base_url")
    if _get(data, path) == _OLD_GEMINI_URL:
        media = _get(data, MEDIA)
        # An unresolved reference might work on a later launch. Preserve the
        # endpoint for it and for users who need to re-enter an archived key.
        has_saved_source = any(
            str(media.get(field) or "").strip() for field in ("api_key", "api_key_file")
        )
        if not has_saved_source and not resolve_gemini_connection(media).api_key:
            changes.append(Change(path, _OFFICIAL_GEMINI_URL, "old_client_default"))
    return changes


def clear_old_client_endpoints(config_path: str | Path) -> list[str]:
    """The sole endpoint exception to additive upgrades: change three exact old defaults."""
    config_path = Path(config_path)
    if (config_path.parent / "run_server.py").exists():
        return []
    raw = config_path.read_bytes()
    text, bom, newline = decode_config(raw)
    changes = old_client_endpoint_changes(config_path, text)
    if changes:
        updated = apply_changes(text, changes)
        backup_config(config_path, raw, "before-endpoint-defaults")
        write_atomic(config_path, encode_config(updated, bom, newline))
    return [".".join(change.path) for change in changes]


_OLD_WATCH_PACE = {"budget_refill_seconds": 150, "budget_max": 3}
_NEW_WATCH_PACE = {"budget_refill_seconds": 720, "budget_max": 2}
_OLD_MEDIA_KEY_FILE = "local_config/gemini_video_api_key.txt"


def update_old_video_defaults(config_path: str | Path) -> list[str]:
    """Move untouched watch-together pacing and the retired key file to the new defaults.

    The two pacing values move only as a pair, so any pace the user set stays. The
    key file setting is cleared only while the file it names does not exist.
    """
    config_path = Path(config_path)
    if (config_path.parent / "run_server.py").exists():
        return []
    raw = config_path.read_bytes()
    text, bom, newline = decode_config(raw)
    data = load_plain(text)
    changes = []
    if all(_get(data, (*WATCH, field)) == value for field, value in _OLD_WATCH_PACE.items()):
        changes += [
            Change((*WATCH, field), value, "old_client_default")
            for field, value in _NEW_WATCH_PACE.items()
        ]
    key_file = (*MEDIA, "api_key_file")
    if (
        _get(data, key_file) == _OLD_MEDIA_KEY_FILE
        and not (config_path.parent / _OLD_MEDIA_KEY_FILE).exists()
    ):
        changes.append(Change(key_file, None, "old_client_default"))
    if changes:
        updated = apply_changes(text, changes)
        backup_config(config_path, raw, "before-video-defaults")
        write_atomic(config_path, encode_config(updated, bom, newline))
    return [".".join(change.path) for change in changes]


def replace_default_angry_reference(
    config_path: str | Path, factory_path: str | Path
) -> bool:
    """Update the shipped reference as a unit, using only the matching factory."""
    config_path, factory_path = Path(config_path), Path(factory_path)
    if (config_path.parent / "run_server.py").exists() or config_path.resolve() == factory_path.resolve():
        return False
    raw = config_path.read_bytes()
    text, bom, newline = decode_config(raw)
    if _get(load_plain(text), ANGRY_REFERENCE) != OLD_ANGRY_REFERENCE:
        return False
    factory = load_plain(decode_config(factory_path.read_bytes())[0])
    if _get(factory, ANGRY_REFERENCE) != NEW_ANGRY_REFERENCE:
        return False
    updated = apply_changes(text, [Change(ANGRY_REFERENCE, NEW_ANGRY_REFERENCE, "voice_reference")])
    backup_config(config_path, raw, "before-angry-reference")
    write_atomic(config_path, encode_config(updated, bom, newline))
    return True


# -- Setting values ------------------------------------------------------------

MISSING = object()


def _get(data: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(data, Mapping) or key not in data:
            return MISSING
        data = data[key]
    return data


def _set_data(data: Any, path: tuple[str, ...], value: Any) -> None:
    for key in path[:-1]:
        if not isinstance(data.get(key), dict):
            data[key] = {}
        data = data[key]
    data[path[-1]] = value


def _plain_safe(value: str) -> bool:
    if not value or value != value.strip() or "\n" in value:
        return False
    if value[0] in "-?:,[]{}#&*!|>'\"%@`" or ": " in value or " #" in value:
        return False
    try:
        return yaml.safe_load(f"[{value}]") == [value]
    except yaml.YAMLError:
        return False


def _inline(value: Any, style: str | None = None) -> str:
    if isinstance(value, str):
        if style == "'" and "\n" not in value:
            return "'" + value.replace("'", "''") + "'"
        if style is None and _plain_safe(value):
            return value
    rendered = json.dumps(value, ensure_ascii=False)
    for character in ("\x85", " ", " "):
        rendered = rendered.replace(character, f"\\u{ord(character):04x}")
    return rendered


def _block_scalar(value: str, indent: int) -> str | None:
    """Render multi-line text as a literal block, keeping it easy to edit."""

    body = value.rstrip("\n")
    trailing = len(value) - len(body)
    lines = body.split("\n")
    if (
        "\n" not in value
        or trailing > 1
        or not body
        or lines[0].startswith((" ", "\t"))
        or any(not character.isprintable() for character in body.replace("\n", ""))
    ):
        return None
    rendered = ["|" if trailing else "|-"]
    rendered.extend(" " * indent + line if line else "" for line in lines)
    return "\n".join(rendered)


def _render(value: Any, indent: int, style: str | None = None) -> str:
    if isinstance(value, str) and "\n" in value:
        block = _block_scalar(value, indent)
        if block is not None:
            return block
    return _inline(value, style)


def _last_descendant(node: Any) -> Any:
    while isinstance(node, (MappingNode, SequenceNode)) and node.value:
        last = node.value[-1]
        node = last[1] if isinstance(node, MappingNode) else last
    return node


def _replace_node(text: str, key_node: Any, node: Any, value: Any) -> str:
    colon = text.index(":", key_node.end_mark.index)
    indent = key_node.start_mark.column + 2
    if isinstance(node, ScalarNode):
        if node.tag == "tag:yaml.org,2002:null" and node.value == "":
            return text[: colon + 1] + " " + _render(value, indent) + text[colon + 1 :]
        start, end = node.start_mark.index, node.end_mark.index
        comment = ""
        if node.style in ("|", ">"):
            header_end = text.find("\n", start)
            header = text[start : header_end if header_end >= 0 else len(text)]
            if "#" in header:
                comment = header[header.index("#") :]
            end = start + len(text[start:end].rstrip(" \n"))
        else:
            line_end = text.find("\n", end)
            line_end = len(text) if line_end < 0 else line_end
            tail = text[end:line_end]
            if "#" in tail:
                comment = tail[tail.index("#") :]
        rendered = _render(value, indent, node.style)
        if rendered.startswith("|"):
            first, rest = rendered.split("\n", 1)
            if comment:
                first += "  " + comment
                if node.style not in ("|", ">"):
                    end = text.find("\n", end)
                    end = len(text) if end < 0 else end
            rendered = first + "\n" + rest
        return text[:start] + rendered + text[end:]
    end = (
        node.end_mark.index
        if node.flow_style
        else _last_descendant(node).end_mark.index
    )
    return text[: colon + 1] + " " + _inline(value) + text[end:]


def _mapping_block(path: tuple[str, ...], value: Any, indent: int) -> str:
    lines = [
        " " * (indent + 2 * depth) + key + ":" for depth, key in enumerate(path[:-1])
    ]
    column = indent + 2 * (len(path) - 1)
    lines.append(" " * column + path[-1] + ": " + _render(value, column + 2))
    return "\n".join(lines) + "\n"


def set_value(text: str, path: tuple[str, ...], value: Any) -> str:
    """Set one setting, adding missing parent mappings under the deepest one."""

    node = _compose(text)
    for depth, key in enumerate(path):
        found = _lookup(node, key)
        if found is None:
            if not _extendable(node):
                raise ConfigMergeError("unsupported_layout")
            indent = node.value[0][0].start_mark.column
            position = _insert_position(text, node, indent)
            return _insert(text, position, _mapping_block(path[depth:], value, indent))
        key_node, child = found
        if depth == len(path) - 1:
            return _replace_node(text, key_node, child, value)
        node = child
    raise ConfigMergeError("unsupported_layout")


@dataclass(frozen=True)
class Change:
    path: tuple[str, ...]
    value: Any
    reason: str


def apply_changes(factory_text: str, changes: Iterable[Change]) -> str:
    """Write ``changes`` into the factory text; check every other value is intact."""

    changes = list(changes)
    factory_text = _drop_retired_watch_settings(factory_text)
    text = factory_text
    for change in changes:
        text = set_value(text, change.path, change.value)
    expected = load_plain(factory_text)
    for change in changes:
        _set_data(expected, change.path, copy.deepcopy(change.value))
    if load_plain(text) != expected:
        raise ConfigMergeError("verification_failed")
    return text


# -- Old releases --------------------------------------------------------------


def identify_release(version: str | None, has_diary_approval: bool) -> str | None:
    """Group an old source folder with the releases that share its defaults.

    ``pyproject.toml`` is reliable from 2.0.0.  Versions 1.2.1 and 1.2.2 both
    declare 1.2.1, so the diary approval step tells them apart.
    """

    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", str(version or "").strip())
    if match is None:
        return None
    major, minor = int(match[1]), int(match[2])
    if (major, minor) == (1, 2):
        return "1.2.2-2.1" if has_diary_approval else "1.2.1"
    if major == 2 and minor < 2:
        return "1.2.2-2.1"
    if (major, minor) == (2, 2):
        return "2.2"
    if (major, minor) == (3, 0):
        return "3.0"
    return None


def _canonical(value: Any) -> Any:
    if isinstance(value, str):
        lines = value.replace("\r\n", "\n").split("\n")
        return "\n".join(line.rstrip() for line in lines).rstrip("\n")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_canonical(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    return value


def value_digest(value: Any) -> str:
    encoded = json.dumps(
        _canonical(value), sort_keys=True, ensure_ascii=False, default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


class ReleaseDefaults:
    """What old releases shipped: ``conf.yaml`` value digests and asset names."""

    def __init__(self, table: Mapping | None = None):
        if table is None:
            table = json.loads(DEFAULTS_FILE.read_text(encoding="utf-8"))
        self.releases: Mapping = table["defaults"]
        self.shipped: Mapping = table.get("shipped", {})

    def is_default(
        self, release: str | None, path: tuple[str, ...], value: Any
    ) -> bool:
        """Without an identified release, any release's default counts."""

        names = [release] if release in self.releases else list(self.releases)
        digest = value_digest(value)
        key = ".".join(path)
        return any(digest in self.releases[name].get(key, ()) for name in names)


def _leaves(node: Any, path: tuple[str, ...]) -> Iterable[tuple[tuple[str, ...], Any]]:
    if isinstance(node, Mapping) and node:
        for key, value in node.items():
            yield from _leaves(value, (*path, str(key)))
    elif node is not MISSING:
        yield path, node


def _matches(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    return len(pattern) == len(path) and all(
        part in ("*", name) for part, name in zip(pattern, path)
    )


def _service_block(path: tuple[str, ...]) -> bool:
    return any(_matches(pattern, path) for pattern in SERVICE_BLOCKS)


def _local_address(url: Any) -> bool:
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url if "//" in url else "//" + url)
        host = (parsed.hostname or "").encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError):
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # A LAN computer can have a single DNS label. Numeric and hexadecimal
        # IPv4 spellings can also be a single label, but are not computer names.
        return (
            parsed.scheme in {"", "http", "https"}
            and bool(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", host))
            and any("a" <= ch <= "z" for ch in host)
            and re.fullmatch(r"0x[0-9a-f]+", host) is None
        )
    return address.is_loopback or address.is_private or address.is_unspecified


class _Carry:
    def __init__(
        self,
        factory: Mapping,
        old: Mapping,
        release: str | None,
        defaults: ReleaseDefaults,
        environment: Mapping[str, str],
        script_environment: Mapping[str, str],
        media_key_elsewhere: bool,
    ):
        self.factory = factory
        self.old = old
        self.release = release
        self.defaults = defaults
        self.environment = environment
        self.script = script_environment
        self.media_key_elsewhere = media_key_elsewhere
        self.changes: dict[tuple[str, ...], Change] = {}
        self.media_has_key = False

    def changed(self, path: tuple[str, ...]) -> bool:
        value = _get(self.old, path)
        return value is not MISSING and not self.defaults.is_default(
            self.release, path, value
        )

    def resolve(self, value: Any) -> Any:
        """Expand references only the old launch script defined.

        References to real environment variables stay as written, because the
        new client passes the system environment on to the backend.  Returns
        :data:`MISSING` when a reference has no usable value anywhere.
        """

        if not isinstance(value, str):
            return value
        names = ENV_REFERENCE.findall(value)
        if not names:
            return value
        if all(self.environment.get(name, "").strip() for name in names):
            return value

        def substitute(match: re.Match) -> str:
            name = match.group(1)
            if self.environment.get(name, "").strip():
                return match.group(0)
            replacement = self.script.get(name, "").strip()
            if not replacement or any(mark in replacement for mark in PLACEHOLDERS):
                raise KeyError(name)
            return replacement

        try:
            return ENV_REFERENCE.sub(substitute, value)
        except KeyError:
            return MISSING

    def user_key(self, path: tuple[str, ...]) -> bool:
        if path == _MEDIA_KEY and not self.media_has_key:
            return False
        value = _get(self.old, path)
        if not isinstance(value, str) or not value.strip():
            return False
        if ENV_REFERENCE.search(value):
            return self.resolve(value) is not MISSING
        return not self.defaults.is_default(self.release, path, value)

    def take(self, path: tuple[str, ...], reason: str) -> None:
        if path[:-1] == WATCH and path[-1] in RETIRED_WATCH_FIELDS:
            return
        if path == _MEDIA_KEY and not self.media_has_key:
            return
        value = _get(self.old, path)
        if value is MISSING or path in self.changes:
            return
        value = self.resolve(value)
        if value is MISSING:
            return
        current = _get(self.factory, path)
        if current is MISSING:
            known = path[:2] == (*CHARACTER, "memory_models") or (
                path[-1] in OPTIONAL_FIELDS
                and _get(self.factory, path[:-1]) is not MISSING
            )
            if not known:
                return
        elif isinstance(current, Mapping) and current:
            return  # never replace a whole section with a single value
        elif current == value:
            return
        self.changes[path] = Change(path, copy.deepcopy(value), reason)

    def take_block(self, block: tuple[str, ...], reason: str) -> None:
        """Connection settings always follow their service; others if changed."""

        node = _get(self.old, block)
        if not isinstance(node, Mapping):
            return
        for field in node:
            path = (*block, str(field))
            if str(field) in CONNECTION_FIELDS or KEY_FIELD.search(str(field)):
                if KEY_FIELD.search(str(field)) and not self.user_key(path):
                    continue
                self.take(path, reason)
            elif self.changed(path):
                self.take(path, reason)

    def keys(self) -> None:
        for path, _ in list(_leaves(self.old, ())):
            if not KEY_FIELD.search(path[-1]) or not self.user_key(path):
                continue
            self.take(path, "key")
            if _service_block(path[:-1]):
                self.take_block(path[:-1], "key")

    def brain(self) -> None:
        path = (*BASIC_AGENT, "llm_provider")
        provider = _get(self.old, path)
        if not isinstance(provider, str):
            return
        block = (*LLM_CONFIGS, provider)
        if _get(self.factory, block) is MISSING:
            return
        keyed = self.user_key((*block, "llm_api_key"))
        local = provider in LOCAL_PROVIDERS or _local_address(
            _get(self.old, (*block, "base_url"))
        )
        if keyed or (local and self.changed(path)):
            self.take(path, "brain")
            self.take_block(block, "brain")

    def agent_choice(self) -> None:
        path = (*AGENT, "conversation_agent_choice")
        if self.changed(path):
            self.take(path, "brain")
            choice = _get(self.old, path)
            self.tree((*AGENT_SETTINGS, str(choice)), "brain")

    def tree(self, root: tuple[str, ...], reason: str, accept: Callable | None = None):
        for path, value in list(_leaves(_get(self.old, root), root)):
            if self.changed(path) and (accept is None or accept(path, value)):
                self.take(path, reason)

    def identity(self) -> None:
        for name in IDENTITY_FIELDS:
            path = (*CHARACTER, name)
            if self.changed(path):
                self.take(path, "persona")

    def angry_reference(self) -> None:
        old = _get(self.old, ANGRY_REFERENCE)
        current = _get(self.factory, ANGRY_REFERENCE)
        if not isinstance(old, Mapping) or not isinstance(current, Mapping) or old == current:
            return
        is_default = old == OLD_ANGRY_REFERENCE or (
            old.keys() == OLD_ANGRY_REFERENCE.keys()
            and all(self.defaults.is_default(self.release, (*ANGRY_REFERENCE, field), value)
                    for field, value in old.items())
        )
        if not is_default:
            self.changes[ANGRY_REFERENCE] = Change(ANGRY_REFERENCE, copy.deepcopy(old), "voice_reference")

    def run(self) -> list[Change]:
        from .video_analysis import resolve_gemini_connection

        media = _get(self.old, MEDIA)
        if isinstance(media, Mapping) and str(media.get("api_key") or "").strip():
            environment = {**self.script, **{k: v for k, v in self.environment.items() if v.strip()}}
            self.media_has_key = bool(resolve_gemini_connection(media, environment=environment).api_key)
        self.keys()
        self.angry_reference()
        if self.media_key_elsewhere:
            self.take_block(MEDIA, "key")
        self.brain()
        self.agent_choice()
        self.tree((*BASIC_AGENT, "official_route"), "official_route")
        for path, value in list(_leaves(self.old, ())):
            if path[-1] == "proxy_url" and value and self.changed(path):
                self.take(path, "proxy")
        self.identity()
        for root in MEMORY_SWITCH_ROOTS:
            self.tree(root, "memory", lambda _, value: isinstance(value, bool))
        self.tree(MEDIA, "media")
        self.tree(("live_config", "bilibili_live"), "live")
        for path, value in list(
            _leaves(
                _get(self.old, (*CHARACTER, "memory_models")),
                (*CHARACTER, "memory_models"),
            )
        ):
            if value not in (None, ""):
                self.take(path, "memory_models")
        return list(self.changes.values())


def carry_old_settings(
    factory: Mapping,
    old: Mapping,
    *,
    release: str | None,
    defaults: ReleaseDefaults | None = None,
    environment: Mapping[str, str] | None = None,
    script_environment: Mapping[str, str] | None = None,
    media_key_elsewhere: bool = False,
) -> list[Change]:
    """Choose which of an old config's values move into the new release.

    ``factory`` is the new release's parsed config and ``old`` the old one with
    ``conf.local.yaml`` already applied.  ``script_environment`` holds the
    variables a private launch script set for the old version.
    ``media_key_elsewhere`` preserves the remembered video endpoint for manual
    key re-entry or for a complete environment pair at that endpoint.
    """

    return _Carry(
        factory,
        old,
        release,
        defaults or ReleaseDefaults(),
        os.environ if environment is None else environment,
        script_environment or {},
        media_key_elsewhere,
    ).run()


def drop_missing_assets(
    changes: Iterable[Change], program_root: str | Path
) -> tuple[list[Change], list[str]]:
    """Leave out avatar and model names the new release does not ship.

    Custom avatars and Live2D models are not copied, so the new release's own
    defaults stay in place of a reference that would point nowhere.
    """

    root = Path(program_root)
    try:
        entries = json.loads((root / "model_dict.json").read_text(encoding="utf-8-sig"))
        models = {entry.get("name") for entry in entries}
    except (OSError, ValueError, AttributeError):
        models = set()
    kept: list[Change] = []
    dropped: list[str] = []
    for change in changes:
        name = str(change.value)
        if change.path == (*CHARACTER, "avatar"):
            usable = not name or (
                Path(name).name == name and (root / "avatars" / name).is_file()
            )
        elif change.path == (*CHARACTER, "live2d_model_name"):
            usable = change.value in models
        else:
            usable = True
        if usable:
            kept.append(change)
        else:
            dropped.append(".".join(change.path))
    return kept, dropped


def carry_current_keys(
    factory: Mapping, current: Mapping, changes: Iterable[Change],
    *, environment: Mapping[str, str] | None = None,
) -> list[Change]:
    """Keep keys already typed into the new installation that the old one lacks."""

    chosen = {change.path: change for change in changes}
    for path, value in list(_leaves(current, ())):
        if not KEY_FIELD.search(path[-1]) or not isinstance(value, str):
            continue
        if not value.strip() or value == _get(factory, path):
            continue
        existing = chosen.get(path)
        if existing is not None and str(existing.value).strip():
            continue
        if _get(factory, path) is MISSING and path[:2] != (*CHARACTER, "memory_models"):
            continue
        block = path[:-1]
        node = _get(current, block)
        if path == _MEDIA_KEY:
            from .video_analysis import resolve_gemini_connection

            if not resolve_gemini_connection(node, environment=environment).api_key:
                continue
            # The current key must keep its own address, even when it matches
            # the new factory address and the old installation used another.
            for field in ("base_url", "model"):
                if node.get(field):
                    sibling = (*block, field)
                    chosen[sibling] = Change(sibling, node[field], "current_key")
        chosen[path] = Change(path, value, "current_key")
        if not _service_block(block) or not isinstance(node, Mapping):
            continue
        for field, setting in node.items():
            sibling = (*block, str(field))
            if (
                str(field) in CONNECTION_FIELDS
                and setting not in (None, "")
                and setting != _get(factory, sibling)
                and sibling not in chosen
            ):
                chosen[sibling] = Change(sibling, setting, "current_key")
    return list(chosen.values())
