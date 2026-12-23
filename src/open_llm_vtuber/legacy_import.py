"""Copy an older source installation into a zero-install data folder (MON-276).

The desktop client runs this with the bundled Python::

    python -m open_llm_vtuber.legacy_import inspect --source <old folder> \\
        --data-root <data> --program-root <app>
    python -m open_llm_vtuber.legacy_import import --source <old folder> \\
        --data-root <data> --program-root <app> [--recent-only]
    python -m open_llm_vtuber.legacy_import cleanup --data-root <data>
    python -m open_llm_vtuber.legacy_import set-key --data-root <data>

``--current-config`` names the ``conf.yaml`` of the installation being replaced,
so keys already typed there survive.  ``inspect --own-port`` names the running
new backend's port, so it is not mistaken for the old one.  With
``--key-from-stdin``, ``import`` reads a DeepSeek key from the first line of
standard input.  ``set-key`` always reads it from there and writes it into the
installation's own settings, for a key typed before an import was given up.

The old folder is only ever read.  Files are copied into a staging folder, each
copy is checked against what was read, and ``conf.yaml`` is moved into place
last.  Only one import works on an installation at a time.  Output is client
protocol lines; logs carry counts and categories, never keys or conversations.
"""

from __future__ import annotations

import argparse
import ast
import errno
import hashlib
import io
import json
import os
import re
import shutil
import socket
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from . import config_merge as merge
from .client_launch import (
    CLIENT_EVENT_PREFIX,
    MEMORY_START_SCHEMA_VERSION,
    memory_day_for,
    memory_start_path,
)
from .memory.diary_review import (
    APPROVAL_SCHEMA_VERSION,
    approval_path,
    diary_approval_status,
    sha256_file,
)
from .memory.diary_sources import history_days, history_files, pending_chat_diary_days
from .video_analysis import _is_usable_api_key, resolve_gemini_connection

RECENT_DAYS = 7
SPACE_MARGIN = 200 * 1024 * 1024
YUAN_PER_DIARY = 0.1  # three DeepSeek calls, measured in December 2026
STAGING_PREFIX = ".importing-"
MOVES_FILE = "moves.json"
# Beside the data folder, which may be moved aside while an import runs.
LOCK_FILE = "legacy-import.lock"
LOCK_BYTE = 1 << 20  # past the content, so the holder's id stays readable
LOCK_WAIT_SECONDS = 30.0
# How the client starts this importer; a left-over process is recognised by it.
IMPORTER_COMMAND = re.compile(r"(?<!\S)-m\s+open_llm_vtuber\.legacy_import(?!\S)")
# Written into the new data: where it came from, so that nothing left over from
# the older version is used to find the album again.
IMPORT_MARKER = "imported_from.json"
# A personal QQ bot's chats carry this in their first record.
QQ_HISTORY_MARK = re.compile(rb'"source_channel"\s*:\s*"qq_private"')
# Locks, caches and half-finished work stay behind; none of it is memory.
SKIPPED_DIRECTORIES = frozenset(
    {
        "locks",
        ".memory_runtime_cache",
        ".memory_test_cache",
        ".periodic-memory",
        ".child_event_staging",
        ".generation",
        "__pycache__",
    }
)
SKIPPED_SUFFIXES = (".lock", ".tmp")
OFFICIAL_ENVIRONMENT = ("RINNE_OFFICIAL_ANTHROPIC_KEY", "RINNE_OPENAI_API_KEY")
MEDIA_KEY = (*merge.MEDIA, "api_key")
MEDIA_KEY_FILE = (*merge.MEDIA, "api_key_file")
DEFAULT_MEDIA_KEY_FILE = "local_config/gemini_video_api_key.txt"


class LegacyImportError(Exception):
    """A fixed category the client can explain; no paths or file contents."""


@dataclass
class CodeKeys:
    """Keys the old version read from its Python files or launch scripts."""

    deepseek: str = ""
    bocha: str = ""
    other_service: bool = False


@dataclass
class OldInstall:
    root: Path
    version: str
    release: str | None
    config: dict
    conf_uid: str
    history: Path
    library: Path | None
    library_is_character: bool
    script_environment: dict[str, str] = field(default_factory=dict)
    code: CodeKeys = field(default_factory=CodeKeys)
    # The new installation, when it sits inside the old folder.
    skip: tuple[Path, ...] = ()

    @property
    def approve_existing_diaries(self) -> bool:
        """1.2.1 never asked for diary approval, so its diaries count as approved."""

        if self.release is not None:
            return self.release == "1.2.1"
        return not any(self.history.glob("*/diary_reviews"))


# -- Reading the old folder ----------------------------------------------------


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    encodings = ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ()
    for encoding in (*encodings, "utf-8-sig", "gbk"):
        try:
            return raw.decode(encoding).replace("\r\n", "\n")
        except UnicodeDecodeError:
            continue
    raise LegacyImportError("unreadable_file")


def _inside(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return False


def _overlay(target: dict, source: Mapping) -> None:
    """``conf.local.yaml`` as older releases layered it over ``conf.yaml``."""

    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _overlay(target[key], value)
        else:
            target[key] = value


def _old_config(root: Path) -> dict:
    try:
        config = merge.load_plain(_read_text(root / "conf.yaml"))
        local = root / "conf.local.yaml"
        if local.is_file() and isinstance(config, dict):
            overlay = merge.load_plain(_read_text(local))
            if isinstance(overlay, Mapping):
                media = merge._get(overlay, merge.MEDIA)
                _overlay(config, overlay)
                if isinstance(media, Mapping) and ("base_url" in media) != ("api_key" in media):
                    # A partial overlay does not say that the inherited half
                    # of the connection belongs with it.
                    merge._get(config, merge.MEDIA)["api_key"] = ""
    except merge.ConfigMergeError:
        raise LegacyImportError("invalid_config") from None
    if not isinstance(config, dict) or not isinstance(
        config.get("character_config"), Mapping
    ):
        raise LegacyImportError("invalid_config")
    return config


def _script_environment(root: Path) -> dict[str, str]:
    """Variables the old launch scripts set, such as ``start_rinne_private.ps1``."""

    values: dict[str, str] = {}
    assignments = (
        (
            root / "local_config" / "start_rinne_private.ps1",
            re.compile(
                r"""^\s*\$env:(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|\$env:(\w+))"""
                r"""\s*(?:#.*)?$"""
            ),
        ),
        (
            root / "启动凛祢.bat",
            re.compile(
                r"""^\s*@?set\s+(?:"(\w+)=([^"]*)"|(\w+)=(.*?))\s*$""", re.IGNORECASE
            ),
        ),
    )
    for path, pattern in assignments:
        if not path.is_file():
            continue
        try:
            lines = _read_text(path).split("\n")
        except (OSError, LegacyImportError):
            continue
        for line in lines:
            match = pattern.match(line)
            if match is None:
                continue
            if path.suffix == ".ps1":
                name = match[1]
                value = match[2] if match[2] is not None else match[3]
                reference = re.fullmatch(r"\$\{?env:(\w+)\}?", match[2] or "")
                if reference or value is None:
                    value = values.get(reference[1] if reference else match[4], "")
            else:
                name = match[1] or match[3]
                value = match[2] if match[1] else match[4]
                reference = re.fullmatch(r"%(\w+)%", value or "")
                if reference:
                    value = values.get(reference[1], "")
            if value and not any(mark in value for mark in merge.PLACEHOLDERS):
                values[name] = value.strip()
    return values


def _python_tree(path: Path) -> ast.Module | None:
    if not path.is_file():
        return None
    try:
        return ast.parse(_read_text(path))
    except (OSError, SyntaxError, ValueError, LegacyImportError):
        return None


def _assigned(tree: ast.Module | None, name: str) -> ast.expr | None:
    value = None
    for node in tree.body if tree else ():
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            value = node.value
    return value


def _literal(node: ast.expr | None) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip()
    return ""


def _address(
    node: ast.expr | None, environment: Mapping[str, str], fallback: str
) -> str:
    """The URL a Python setting names, without running the file."""

    if _literal(node):
        return _literal(node)
    if isinstance(node, ast.Call) and len(node.args) == 2:
        override = environment.get(_literal(node.args[0]), "")
        return override or _literal(node.args[1]) or fallback
    return fallback


def _is_deepseek(url: str) -> bool:
    host = (urlsplit(url if "//" in url else "//" + url).hostname or "").lower()
    return host == "deepseek.com" or host.endswith(".deepseek.com")


def _code_keys(root: Path, script: Mapping[str, str]) -> CodeKeys:
    diary = _python_tree(root / "diary_generator.py")
    memory = _python_tree(root / "memory_generation_config.py")
    diary_url = _address(_assigned(diary, "LLM_API_URL"), script, "")
    memory_url = _address(_assigned(memory, "BASE_URL"), script, diary_url)
    candidates = [
        (_literal(_assigned(diary, "LLM_API_KEY")), diary_url),
        (_literal(_assigned(memory, "API_KEY")), memory_url),
        (
            script.get("DIARY_LLM_API_KEY", ""),
            script.get("DIARY_LLM_API_URL", diary_url),
        ),
        (script.get("MEMORY_GENERATION_API_KEY", ""), memory_url),
        (script.get("RINNE_APINEBULA_API_KEY", ""), "https://apinebula.ai"),
    ]
    candidates = [
        (key, url)
        for key, url in candidates
        if key and not any(mark in key for mark in merge.PLACEHOLDERS)
    ]
    # 1.2.1 had the search key written inside a function body.
    bocha = ""
    tools = _python_tree(root / "src" / "open_llm_vtuber" / "mcpp" / "tool_executor.py")
    for node in ast.walk(tools) if tools else ():
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "BOCHA_API_KEY"
            for target in node.targets
        ):
            bocha = _literal(node.value) or bocha
    return CodeKeys(
        deepseek=next((key for key, url in candidates if _is_deepseek(url)), ""),
        bocha=bocha or script.get("BOCHA_API_KEY", ""),
        other_service=any(not _is_deepseek(url) for _, url in candidates),
    )


def recognise(
    source: str | Path,
    data_root: str | Path,
    program_root: str | Path,
    environment: Mapping[str, str] | None = None,
) -> OldInstall:
    environment = os.environ if environment is None else environment
    root = Path(source)
    if not root.is_dir():
        raise LegacyImportError("not_found")
    root = root.resolve()
    if (root / "rinne-app.json").exists():
        raise LegacyImportError("packaged_app")
    if not all(
        (root / name).is_file()
        for name in ("conf.yaml", "run_server.py", "pyproject.toml")
    ):
        raise LegacyImportError("not_old_folder")
    data_root, program_root = Path(data_root).resolve(), Path(program_root).resolve()
    # The new installation may sit inside the old folder, when that folder was
    # chosen as its location; it is then left out of the copy.  The old folder
    # may not be the new installation, nor sit inside its data or program.
    install = data_root.parent
    if root == install or _inside(root, data_root) or _inside(root, program_root):
        raise LegacyImportError("overlaps_new_install")
    new_folders = (
        (install,)
        if program_root == install / "runtime" / "app"
        else (data_root, program_root)
    )
    skip = tuple(folder for folder in new_folders if _inside(folder, root))

    declared = re.search(
        r'(?m)^version\s*=\s*"([^"]+)"', _read_text(root / "pyproject.toml")
    )
    version = declared[1] if declared else ""
    release = merge.identify_release(
        version, "wait_for_diary_approval" in _read_text(root / "run_server.py")
    )
    config = _old_config(root)
    conf_uid = str(config["character_config"].get("conf_uid") or "rinne_01")
    if Path(conf_uid).name != conf_uid:
        conf_uid = "rinne_01"
    script = _script_environment(root)

    # Releases after 1.2.1 could keep chats and the album outside the folder.
    def override(name: str) -> Path | None:
        value = (environment.get(name) or script.get(name) or "").strip()
        if not value or release == "1.2.1":
            return None
        path = Path(os.path.expandvars(value)).expanduser()
        path = (root / path).resolve()  # relative to the old folder
        if not path.is_dir():
            return None
        if any(_inside(path, folder) for folder in new_folders):
            return None
        return path

    history = root / "chat_history"
    external = override("RINNE_DATA_ROOT")
    if external is not None and (external / "chat_history").is_dir():
        history = external / "chat_history"
    library, is_character = override("RINNE_LIBRARY_ROOT"), True
    if library is None:
        library, is_character = root / "rinne_library", False
        if not library.is_dir():
            library = None
    return OldInstall(
        root=root,
        version=version,
        release=release,
        config=config,
        conf_uid=conf_uid,
        history=history,
        library=library,
        library_is_character=is_character,
        script_environment=script,
        code=_code_keys(root, script),
        skip=skip,
    )


# -- What there is to copy -----------------------------------------------------


@dataclass(frozen=True)
class CopyItem:
    source: Path
    target: str  # relative to the data folder, with forward slashes
    size: int


def _walk(
    folder: Path, prefix: str, *, memory: bool, skip: tuple[Path, ...] = ()
) -> list[CopyItem]:
    """Files under ``folder``, following folder links.

    In the memory folders, locks, caches and half-finished work are left out.
    The album is the user's own files: only its naming worker's scratch is.
    Nothing under a folder in ``skip`` is listed.
    """

    items: list[CopyItem] = []
    visited: set[str] = set()
    for current, directories, files in os.walk(folder, followlinks=True):
        real = os.path.realpath(current)
        relative = Path(current).relative_to(folder)
        if (
            real in visited
            or relative.parts[-2:] == (".naming", "work")
            or any(_inside(Path(real), other) for other in skip)
        ):
            directories[:] = []
            continue
        visited.add(real)
        directories[:] = sorted(
            name for name in directories if not (memory and name in SKIPPED_DIRECTORIES)
        )
        scratch = memory or ".naming" in relative.parts
        for name in sorted(files):
            if scratch and name.lower().endswith(SKIPPED_SUFFIXES):
                continue
            if memory and name == "memory_start.json" and relative.name == "startup":
                continue
            path = Path(current) / name
            if not path.is_file():  # a broken link has nothing to copy
                continue
            target = "/".join((prefix, *relative.parts, name))
            items.append(CopyItem(path, target, path.stat().st_size))
    return items


def _media_key_file(old: OldInstall) -> tuple[Path | None, str | None]:
    """The video key file to bring along and its new relative path."""

    configured = merge._get(old.config, MEDIA_KEY_FILE)
    value = configured if isinstance(configured, str) else DEFAULT_MEDIA_KEY_FILE
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        path = old.root / path
    elif not _inside(path, old.root):
        return None, None  # the user's own file elsewhere: keep pointing at it
    if not path.is_file():
        path = old.root / DEFAULT_MEDIA_KEY_FILE
    if not path.is_file():
        return None, None
    return path, f"local_config/{path.name}"


def _keep_old_video_address(
    old: OldInstall,
    environment: Mapping[str, str],
    current: Mapping | None,
) -> bool:
    """Preserve an address for a complete environment pair or manual key re-entry."""
    media = merge._get(old.config, merge.MEDIA)
    if isinstance(media, Mapping) and media.get("base_url") and resolve_gemini_connection(
        media, environment=environment,
    ).api_key:
        return True
    # An archived file is only a reason to remember the endpoint. It is never
    # a source of connection credentials for the new installation.
    typed = merge._get(current, MEDIA_KEY) if current is not None else ""
    if isinstance(typed, str) and typed.strip():
        return False
    path, _ = _media_key_file(old)
    if path is None:
        # The user's own key file can be outside the installation.
        configured = merge._get(old.config, MEDIA_KEY_FILE)
        if not isinstance(configured, str):
            return False
        path = Path(os.path.expandvars(configured)).expanduser()
        if not path.is_absolute():
            return False
    try:
        return path.stat().st_size <= 4096 and _is_usable_api_key(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError):
        return False


def _terminology(old: OldInstall, program_root: Path) -> Path | None:
    """The speech word list, only when the user edited it."""

    path = old.root / "asr_terminology.json"
    if not path.is_file():
        return None
    try:
        mine = json.loads(_read_text(path))
        shipped = json.loads(_read_text(program_root / "asr_terminology.json"))
    except (OSError, ValueError, LegacyImportError):
        return path
    return path if mine != shipped else None


def copy_plan(old: OldInstall, program_root: Path) -> list[CopyItem]:
    items: list[CopyItem] = []
    if old.history.is_dir():
        items += _walk(old.history, "chat_history", memory=True, skip=old.skip)
    if old.library is not None:
        prefix = (
            "rinne_library/rinne_01" if old.library_is_character else "rinne_library"
        )
        items += _walk(old.library, prefix, memory=False, skip=old.skip)
    key_file, key_target = _media_key_file(old)
    if key_file is not None:
        items.append(CopyItem(key_file, key_target, key_file.stat().st_size))
    words = _terminology(old, program_root)
    if words is not None:
        items.append(CopyItem(words, "asr_terminology.json", words.stat().st_size))
    return items


def _characters(history: Path) -> list[Path]:
    return sorted(path for path in history.glob("*") if path.is_dir())


def _chat_days(history: Path) -> set[date]:
    days: set[date] = set()
    for character in _characters(history):
        for path in history_files(character):
            try:
                days |= history_days(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    return days


def _has_diary(character: Path, day: date) -> bool:
    diary = character / "diaries" / f"diary_{day.isoformat()}.txt"
    return diary.is_file() and diary.stat().st_size > 0


def diary_backlog(old: OldInstall, now: datetime) -> tuple[list[date], list[date]]:
    """Days the first start will ask about, and the ones it has to write.

    Older chat days are backfilled; yesterday gets a diary even when empty.
    """

    character = old.history / old.conf_uid
    if not character.is_dir():
        return [], []
    latest = memory_day_for(now) - timedelta(days=1)
    pending = pending_chat_diary_days(character, latest)
    diary = character / "diaries" / f"diary_{latest.isoformat()}.txt"
    status = diary_approval_status(character, latest.isoformat(), diary)
    if status not in {"approved", "changed"}:
        pending.append(latest)
    if old.approve_existing_diaries:
        pending = [day for day in pending if not _has_diary(character, day)]
    return pending, [day for day in pending if not _has_diary(character, day)]


def _recent_start(now: datetime) -> date:
    return memory_day_for(now) - timedelta(days=RECENT_DAYS)


def _plugins(root: Path) -> set[str]:
    try:
        return set(json.loads(_read_text(root / "mcp_servers.json"))["mcp_servers"])
    except (OSError, ValueError, KeyError, TypeError, LegacyImportError):
        return set()


def _custom_assets(old: OldInstall, program_root: Path) -> dict[str, int]:
    """User additions that stay behind because upgrades replace the program.

    Anything any release shipped, including files since removed, is not one.
    """

    shipped = merge.ReleaseDefaults().shipped
    counts = {}
    for label, folder in (
        ("backgrounds", "backgrounds"),
        ("avatars", "avatars"),
        ("characters", "characters"),
        ("live2d", "live2d-models"),
    ):
        mine = old.root / folder
        if not mine.is_dir():
            continue
        known = {path.name for path in (program_root / folder).glob("*")}
        known.update(shipped.get(folder, ()))
        added = [
            path
            for path in mine.glob("*")
            if path.name not in known and not path.name.startswith(".")
        ]
        if added:
            counts[label] = len(added)
    added_plugins = (
        _plugins(old.root) - _plugins(program_root) - set(shipped.get("plugins", ()))
    )
    if added_plugins:
        counts["plugins"] = len(added_plugins)
    return counts


# -- Settings ------------------------------------------------------------------


@dataclass
class ConfigResult:
    text: str
    data: dict
    dropped: list[str]

    @property
    def deepseek_key(self) -> str:
        """``none`` needed, ``required`` to chat, or ``optional`` for memory."""

        key = merge._get(self.data, merge.DEEPSEEK_KEY)
        if isinstance(key, str) and key.strip():
            names = merge.ENV_REFERENCE.findall(key)
            if all(os.environ.get(name, "").strip() for name in names):
                return "none"
        brain = merge._get(self.data, (*merge.BASIC_AGENT, "llm_provider"))
        return "required" if brain == "deepseek_llm" else "optional"


def _set_if_empty(
    changes: dict, factory: Mapping, path: tuple[str, ...], value: str, reason: str
) -> None:
    current = changes[path].value if path in changes else merge._get(factory, path)
    if value and (current is merge.MISSING or current in ("", None)):
        changes[path] = merge.Change(path, value, reason)


def _invalid_locations(data: dict) -> list[tuple[str, ...]]:
    from pydantic import ValidationError

    from .config_manager.utils import validate_config

    try:
        validate_config(data)
    except ValidationError as exc:
        return [tuple(str(part) for part in error["loc"]) for error in exc.errors()]
    return []


def _apply_valid(
    factory_text: str, changes: list[merge.Change]
) -> tuple[str, dict, list[str]]:
    """Drop any carried value the new release rejects, rather than fail to start."""

    dropped: list[str] = []
    for _ in range(4):
        text = merge.apply_changes(factory_text, changes)
        data = merge.load_plain(text)
        locations = _invalid_locations(data)
        if not locations:
            return text, data, dropped
        keep = []
        for change in changes:
            if any(
                change.path[: len(location)] == location
                or location[: len(change.path)] == change.path
                for location in locations
                if location
            ):
                dropped.append(".".join(change.path))
            else:
                keep.append(change)
        if len(keep) == len(changes):
            break
        changes = keep
    raise LegacyImportError("config_error")


def build_config(
    old: OldInstall,
    program_root: Path,
    *,
    current_config: str | Path | None = None,
    deepseek_key: str = "",
    environment: Mapping[str, str] | None = None,
) -> ConfigResult:
    try:
        factory_text = merge.decode_config((program_root / "conf.yaml").read_bytes())[0]
        factory = merge.load_plain(factory_text)
        current = None
        if current_config:
            loaded = merge.load_plain(_read_text(Path(current_config)))
            current = loaded if isinstance(loaded, Mapping) else None
        environment = os.environ if environment is None else environment
        chosen = merge.carry_old_settings(
            factory,
            old.config,
            release=old.release,
            environment=environment,
            script_environment=old.script_environment,
            media_key_elsewhere=_keep_old_video_address(old, environment, current),
        )
        chosen, dropped = merge.drop_missing_assets(chosen, program_root)
        changes = {change.path: change for change in chosen}
        # Never leave a setting pointing back into the old folder.
        for path, change in list(changes.items()):
            value = change.value
            if (
                isinstance(value, str)
                and Path(value).is_absolute()
                and _inside(Path(value), old.root)
            ):
                dropped.append(".".join(path))
                del changes[path]
        key_file, key_target = _media_key_file(old)
        if key_file is not None and key_target != merge._get(factory, MEDIA_KEY_FILE):
            changes[MEDIA_KEY_FILE] = merge.Change(MEDIA_KEY_FILE, key_target, "media")
        _set_if_empty(changes, factory, merge.DEEPSEEK_KEY, old.code.deepseek, "code")
        _set_if_empty(changes, factory, merge.BOCHA_KEY, old.code.bocha, "code")
        chosen = list(changes.values())
        if current is not None:
            chosen = merge.carry_current_keys(factory, current, chosen, environment=environment)
        if deepseek_key:
            chosen = [c for c in chosen if c.path != merge.DEEPSEEK_KEY]
            chosen.append(merge.Change(merge.DEEPSEEK_KEY, deepseek_key, "typed"))
        text, data, rejected = _apply_valid(factory_text, chosen)
    except merge.ConfigMergeError:
        raise LegacyImportError("config_error") from None
    return ConfigResult(text, data, dropped + rejected)


def _connected_qq(old: OldInstall) -> bool:
    """Whether QQ was set up with the old version, which keeps using it."""

    # The official QQ bot needs its SDK installed into the old environment.
    if (old.root / ".venv" / "Lib" / "site-packages" / "qqbot_agent_sdk").is_dir():
        return True
    for character in _characters(old.history):
        for path in history_files(character):
            try:
                with path.open("rb") as stream:
                    head = stream.read(64 * 1024)
            except OSError:
                continue
            if QQ_HISTORY_MARK.search(head):
                return True
    return False


def _notes(old: OldInstall, chat_days: int) -> list[str]:
    notes = []
    if _connected_qq(old):
        notes.append("qq_connected")
    if old.code.other_service:
        notes.append("diary_key_of_another_service_not_used")
    if any(
        old.script_environment.get(name) and not os.environ.get(name, "").strip()
        for name in OFFICIAL_ENVIRONMENT
    ):
        notes.append("official_key_only_in_launch_script")
    if not chat_days:
        notes.append("no_chat_history")
    return notes


def _port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def _backend_running(
    config: Mapping, probe: Callable[[int], bool], own_port: int | None
) -> bool:
    port = merge._get(config, ("system_config", "port"))
    if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
        return False
    # A listener on our own port is this installation, not the old one.
    return port != own_port and probe(port)


def inspect_install(
    old: OldInstall,
    program_root: Path,
    *,
    now: datetime | None = None,
    current_config: str | Path | None = None,
    probe: Callable[[int], bool] = _port_in_use,
    own_port: int | None = None,
) -> dict[str, Any]:
    now = now or datetime.now()
    items = copy_plan(old, program_root)
    days = _chat_days(old.history)
    pending, missing = diary_backlog(old, now)
    start = _recent_start(now)
    result = build_config(old, program_root, current_config=current_config)
    return {
        "version": old.version,
        "release": old.release,
        "chat_days": len(days),
        "diaries": sum(
            1
            for item in items
            if re.search(r"/diaries/diary_[\d-]+\.txt$", item.target) and item.size
        ),
        "album_files": sum(
            1
            for item in items
            if item.target.startswith("rinne_library/")
            and "/.naming/" not in item.target
        ),
        "files": len(items),
        "total_bytes": sum(item.size for item in items),
        "pending_diary_days": len(pending),
        "missing_diary_days": len(missing),
        "recent_pending_diary_days": sum(1 for day in pending if day >= start),
        "recent_missing_diary_days": sum(1 for day in missing if day >= start),
        "estimated_yuan": round(len(missing) * YUAN_PER_DIARY, 1),
        "offer_recent_only": len(pending) > RECENT_DAYS,
        "deepseek_key": result.deepseek_key,
        "old_backend_running": _backend_running(old.config, probe, own_port),
        "custom_assets": _custom_assets(old, program_root),
        "notes": _notes(old, len(days)),
    }


# -- Importing -----------------------------------------------------------------


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy(item: CopyItem, destination: Path, report: Callable[[int], None]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    stamp = item.source.stat()
    with item.source.open("rb") as source, destination.open("xb") as target:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            target.write(chunk)
            size += len(chunk)
            report(len(chunk))
    if destination.stat().st_size != size or _hash(destination) != digest.hexdigest():
        raise LegacyImportError("copy_mismatch")
    os.utime(destination, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def _write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _approve_diaries(history: Path, now: datetime) -> int:
    count = 0
    for character in _characters(history):
        for diary in sorted((character / "diaries").glob("diary_*.txt")):
            day = diary.stem.removeprefix("diary_")
            try:
                date.fromisoformat(day)
            except ValueError:
                continue
            marker = approval_path(character, day)
            if marker.exists() or not diary.stat().st_size:
                continue
            _write_new(
                marker,
                _json_bytes(
                    {
                        "status": "approved",
                        "schema_version": APPROVAL_SCHEMA_VERSION,
                        "memory_day": day,
                        "approved_at": now.astimezone().isoformat(timespec="seconds"),
                        "diary_file": diary.name,
                        "diary_sha256": sha256_file(diary),
                    }
                ),
            )
            count += 1
    return count


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _undo(staging: Path, data_root: Path) -> None:
    """Remove what an unfinished import created; ``conf.yaml`` marks completion."""

    try:
        moves = json.loads((staging / MOVES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        moves = []
    if not (data_root / "conf.yaml").exists():
        for relative in reversed(moves):
            target = data_root / relative
            if _inside(target, data_root) and target.resolve() != data_root.resolve():
                _remove(target)
    shutil.rmtree(staging, ignore_errors=True)


def recover(data_root: Path) -> None:
    """Clean up after an import that was interrupted by a crash or power cut."""

    for staging in sorted(data_root.glob(STAGING_PREFIX + "*")):
        if staging.is_dir():
            _undo(staging, data_root)


def _check_target(data_root: Path) -> None:
    history = data_root / "chat_history"
    if (data_root / "conf.yaml").exists() or any(
        path.is_file() for path in history.rglob("*")
    ):
        raise LegacyImportError("target_not_empty")


def _plan_moves(source: Path, target: Path) -> list[tuple[Path, Path]]:
    moves = []
    for entry in sorted(source.iterdir()):
        destination = target / entry.name
        if not destination.exists():
            moves.append((entry, destination))
        elif entry.is_dir() and destination.is_dir():
            moves += _plan_moves(entry, destination)
        else:
            raise LegacyImportError("target_not_empty")
    return moves


def _move_into_place(staging: Path, content: Path, data_root: Path) -> None:
    moves = _plan_moves(content, data_root)
    moves.sort(key=lambda move: move[1] == data_root / "conf.yaml")
    _write_new(
        staging / MOVES_FILE,
        _json_bytes([move[1].relative_to(data_root).as_posix() for move in moves]),
    )
    for source, destination in moves:
        os.replace(source, destination)


def _try_lock(descriptor: int) -> bool:
    os.lseek(descriptor, LOCK_BYTE, os.SEEK_SET)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


class _Windows:
    """The few process calls needed to recognise an import that was left behind.

    A process is held by a handle, so its id cannot pass to another meanwhile.
    """

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class UnicodeString(ctypes.Structure):
            _fields_ = [
                ("length", wintypes.USHORT),
                ("maximum_length", wintypes.USHORT),
                ("buffer", ctypes.c_void_p),
            ]

        self._ctypes, self._wintypes, self._string = ctypes, wintypes, UnicodeString
        self._kernel = kernel = ctypes.WinDLL("kernel32")
        self._native = ctypes.WinDLL("ntdll")
        handle, dword = wintypes.HANDLE, wintypes.DWORD
        times = ctypes.POINTER(wintypes.FILETIME)
        kernel.OpenProcess.argtypes = (dword, wintypes.BOOL, dword)
        kernel.OpenProcess.restype = handle
        kernel.GetCurrentProcess.restype = handle
        kernel.QueryFullProcessImageNameW.argtypes = (
            handle,
            dword,
            wintypes.LPWSTR,
            ctypes.POINTER(dword),
        )
        kernel.GetProcessTimes.argtypes = (handle, times, times, times, times)
        kernel.TerminateProcess.argtypes = (handle, wintypes.UINT)
        kernel.CloseHandle.argtypes = (handle,)
        self._native.NtQueryInformationProcess.argtypes = (
            handle,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
        )

    def open(self, pid: int) -> int | None:
        return self._kernel.OpenProcess(0x1000 | 0x0001, False, pid)  # query, end

    def current(self) -> int:
        return self._kernel.GetCurrentProcess()

    def image(self, process: int) -> str:
        buffer = self._ctypes.create_unicode_buffer(32768)
        length = self._wintypes.DWORD(len(buffer))
        if not self._kernel.QueryFullProcessImageNameW(
            process, 0, buffer, self._ctypes.byref(length)
        ):
            return ""
        return os.path.normcase(buffer.value)

    def command_line(self, process: int) -> str:
        query = self._native.NtQueryInformationProcess
        size = self._wintypes.ULONG(0)
        information = 60  # ProcessCommandLineInformation, Windows 8.1 and later
        query(process, information, None, 0, self._ctypes.byref(size))
        raw = self._ctypes.create_string_buffer(size.value or 1)
        if query(process, information, raw, len(raw), self._ctypes.byref(size)) < 0:
            return ""
        text = self._string.from_buffer(raw)
        return self._ctypes.wstring_at(text.buffer, text.length // 2)

    def started_at(self, process: int) -> float:
        created, other = self._wintypes.FILETIME(), self._wintypes.FILETIME()
        by = self._ctypes.byref
        if not self._kernel.GetProcessTimes(
            process, by(created), by(other), by(other), by(other)
        ):
            return 0.0
        ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
        return (ticks - 116444736000000000) / 10_000_000  # to Unix time

    def end(self, process: int) -> bool:
        return bool(self._kernel.TerminateProcess(process, 1))

    def close(self, process: int) -> None:
        self._kernel.CloseHandle(process)


def _stop_holder(descriptor: int, stopped: set[int]) -> bool:
    """End the import holding the lock; its client is gone.

    Process ids are reused, so the one in the lock file is only ended when it is
    this same Python running this importer, started before it wrote the file.
    True means the lock came free just then and is now held instead.
    """

    os.lseek(descriptor, 0, os.SEEK_SET)
    holder = os.read(descriptor, 20).decode("ascii", "ignore").strip()
    if os.name != "nt" or not holder.isdigit():
        return False  # nothing to go by: wait for it
    pid = int(holder)
    if not 0 < pid < 2**32 or pid == os.getpid() or pid in stopped:
        return False
    written_at = os.fstat(descriptor).st_mtime
    windows = _Windows()
    process = windows.open(pid)
    if not process:
        return False
    try:
        if not (
            windows.image(process) == windows.image(windows.current()) != ""
            and IMPORTER_COMMAND.search(windows.command_line(process))
            and 0 < windows.started_at(process) <= written_at
        ):
            return False
        if _try_lock(descriptor):
            return True
        stopped.add(pid)
        if windows.end(process):
            logger.warning("[搬家] 上一次的搬家程序还在运行，已经把它停掉。")
        return False
    finally:
        windows.close(process)


@contextmanager
def _single_import(data_root: Path, wait: float = LOCK_WAIT_SECONDS) -> Iterator[None]:
    """Let only one import work on this installation.

    A client that was killed leaves its import running; the next one stops it
    before touching the same folders.
    """

    path = data_root.parent / LOCK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0))
    held = False
    try:
        deadline = time.monotonic() + wait
        stopped: set[int] = set()
        while not _try_lock(descriptor):
            if time.monotonic() >= deadline:
                raise LegacyImportError("import_running")
            time.sleep(0.5)  # the holder may still be writing its id
            if _stop_holder(descriptor, stopped):
                break
        held = True
        os.lseek(descriptor, 0, os.SEEK_SET)
        os.write(descriptor, f"{os.getpid():<20}".encode("ascii"))
        yield
    finally:
        os.close(descriptor)  # also releases the lock
        if held:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass  # another import opened it meanwhile and keeps it


def run_import(
    old: OldInstall,
    data_root: str | Path,
    program_root: str | Path,
    **options: Any,
) -> dict[str, Any]:
    """Copy ``old`` into ``data_root``; see ``_copy_into`` for the options."""

    data_root = Path(data_root).resolve()
    with _single_import(data_root):
        return _copy_into(old, data_root, program_root, **options)


def _copy_into(
    old: OldInstall,
    data_root: Path,
    program_root: str | Path,
    *,
    recent_only: bool = False,
    current_config: str | Path | None = None,
    deepseek_key: str = "",
    now: datetime | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    now = now or datetime.now()
    data_root, program_root = Path(data_root).resolve(), Path(program_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    recover(data_root)
    _check_target(data_root)
    items = copy_plan(old, program_root)
    total = sum(item.size for item in items)
    if shutil.disk_usage(data_root).free < total + SPACE_MARGIN:
        raise LegacyImportError("no_space")
    result = build_config(
        old,
        program_root,
        current_config=current_config,
        deepseek_key=deepseek_key,
    )
    staging = data_root / f"{STAGING_PREFIX}{now:%Y%m%d-%H%M%S}"
    content = staging / "data"
    content.mkdir(parents=True)
    done = 0

    def report(size: int) -> None:
        nonlocal done
        done += size
        if progress:
            progress(done, total)

    try:
        for item in items:
            _copy(item, content / item.target, report)
        approved = (
            _approve_diaries(content / "chat_history", now)
            if old.approve_existing_diaries
            else 0
        )
        if recent_only:
            marker = memory_start_path(content / "chat_history" / old.conf_uid)
            _write_new(
                marker,
                _json_bytes(
                    {
                        "schema_version": MEMORY_START_SCHEMA_VERSION,
                        "first_memory_day": _recent_start(now).isoformat(),
                        "created_at": now.astimezone().isoformat(timespec="seconds"),
                        "reason": "import_recent_days_only",
                    }
                ),
            )
        _write_new(
            content / IMPORT_MARKER,
            _json_bytes(
                {
                    "schema_version": 1,
                    "old_folder": str(old.root),
                    "library": str(old.library) if old.library else None,
                    "imported_at": now.astimezone().isoformat(timespec="seconds"),
                }
            ),
        )
        _write_new(content / "conf.yaml", result.text.encode("utf-8"))
        _move_into_place(staging, content, data_root)
    except BaseException:
        _undo(staging, data_root)
        raise
    shutil.rmtree(staging, ignore_errors=True)

    # The folders a first start expects; the imported conf.yaml is left as is.
    from .data_root import InitializationError, initialize_data_root

    try:
        initialize_data_root(
            data_root,
            program_root / "conf.yaml",
            io.StringIO(""),
            program_root=program_root,
        )
    except InitializationError as error:
        # The import itself is complete; do not report it as failed.
        logger.warning("[搬家] 资料已经搬好，有个别空文件夹没建成（{}）。", error)
    return {
        "release": old.release,
        "files": len(items),
        "bytes": total,
        "approved_diaries": approved,
        "recent_only": recent_only,
        "dropped_settings": result.dropped,
        "deepseek_key": result.deepseek_key,
        "custom_assets": _custom_assets(old, program_root),
        "notes": _notes(old, len(_chat_days(old.history))),
    }


def set_deepseek_key(data_root: Path, key: str) -> None:
    """Write a key typed in the client into this installation's settings."""

    if not key or any(character.isspace() for character in key):
        raise LegacyImportError("argument_error")
    config = data_root / "conf.yaml"
    raw = config.read_bytes()
    try:
        text, bom, newline = merge.decode_config(raw)
        updated = merge.set_value(text, merge.DEEPSEEK_KEY, key)
        if merge._get(merge.load_plain(updated), merge.DEEPSEEK_KEY) != key:
            raise LegacyImportError("config_error")
    except merge.ConfigMergeError:
        raise LegacyImportError("config_error") from None
    merge.backup_config(config, raw, "before-typed-key")
    merge.write_atomic(config, merge.encode_config(updated, bom, newline))


# -- Command line --------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise LegacyImportError("argument_error")


def _emit(event: str, **payload: Any) -> None:
    line = CLIENT_EVENT_PREFIX + json.dumps(
        {"event": event, **payload}, ensure_ascii=False
    )
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _category(error: BaseException) -> str:
    if isinstance(error, LegacyImportError):
        return str(error)
    if isinstance(error, PermissionError):
        return "file_in_use"
    if isinstance(error, OSError) and (
        error.errno == errno.ENOSPC or getattr(error, "winerror", None) == 112
    ):
        return "no_space"
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    try:
        parser = _Parser(prog="python -m open_llm_vtuber.legacy_import")
        commands = parser.add_subparsers(dest="command", required=True)
        for name in ("inspect", "import"):
            command = commands.add_parser(name)
            command.add_argument("--source", required=True)
            command.add_argument("--data-root", required=True)
            command.add_argument("--program-root", required=True)
            command.add_argument("--current-config")
            if name == "inspect":
                command.add_argument("--own-port", type=int)
            else:
                command.add_argument("--recent-only", action="store_true")
                command.add_argument("--key-from-stdin", action="store_true")
        for name in ("cleanup", "set-key"):
            commands.add_parser(name).add_argument("--data-root", required=True)
        args = parser.parse_args(argv)
        if args.command == "cleanup":
            # Stop an import left running, and remove its temporary copy.
            data_root = Path(args.data_root).resolve()
            if data_root.parent.is_dir():
                with _single_import(data_root):
                    recover(data_root)
            return 0
        if args.command == "set-key":
            set_deepseek_key(
                Path(args.data_root).resolve(), sys.stdin.readline().strip()
            )
            return 0
        program_root = Path(args.program_root).resolve()
        old = recognise(args.source, args.data_root, program_root)
        if args.command == "inspect":
            _emit(
                "import_summary",
                **inspect_install(
                    old,
                    program_root,
                    current_config=args.current_config,
                    own_port=args.own_port,
                ),
            )
            return 0
        key = sys.stdin.readline().strip() if args.key_from_stdin else ""
        last = [0.0]

        def progress(done: int, total: int) -> None:
            if done >= total or time.monotonic() - last[0] >= 0.5:
                last[0] = time.monotonic()
                _emit("import_progress", copied_bytes=done, total_bytes=total)

        logger.info("[搬家] 开始复制旧版资料（旧版本：{}）", old.release or "未识别")
        if old.release is None:
            logger.warning(
                "[搬家] 认不出旧版本号，设置按“任一旧版默认值即未改动”处理。"
            )
        outcome = run_import(
            old,
            args.data_root,
            program_root,
            recent_only=args.recent_only,
            current_config=args.current_config,
            deepseek_key=key,
            progress=progress,
        )
        logger.info(
            "[搬家] 完成：{} 个文件，{} 字节，旧版日记记为已批准 {} 篇。",
            outcome["files"],
            outcome["bytes"],
            outcome["approved_diaries"],
        )
        if outcome["dropped_settings"]:
            logger.warning(
                "[搬家] 这些旧设置在新版里用不了，已用新版默认：{}",
                ", ".join(outcome["dropped_settings"]),
            )
        _emit("import_done", **outcome)
        return 0
    except SystemExit:
        raise
    except BaseException as error:
        reason = _category(error)
        logger.error("[搬家] 出错了（{}：{}）", reason, type(error).__name__)
        _emit("import_error", reason=reason)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
