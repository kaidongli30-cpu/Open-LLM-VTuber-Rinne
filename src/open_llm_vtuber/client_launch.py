"""Desktop-client launch mode.

When the desktop client starts this backend itself, it sets
``RINNE_CLIENT_LAUNCH=1``. In that mode the backend:

* prints one-line JSON events, prefixed with ``CLIENT_EVENT_PREFIX``, on
  stdout so the client can show progress and the diary review screen;
* reads one-line JSON commands from stdin while a diary waits for review
  (the backend's web server only starts after that review);
* honours the ports chosen by the client (``RINNE_SERVER_PORT`` and
  ``RINNE_TTS_API_URL``);
* skips diaries for days before a brand-new user's first start.

Without ``RINNE_CLIENT_LAUNCH`` nothing here changes the backend's behaviour,
except that an existing ``memory_start.json`` (written by an earlier client
start) is still honoured.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

from loguru import logger


CLIENT_LAUNCH_ENV = "RINNE_CLIENT_LAUNCH"
SERVER_PORT_ENV = "RINNE_SERVER_PORT"
TTS_API_URL_ENV = "RINNE_TTS_API_URL"
CLIENT_EVENT_PREFIX = "@@RINNE_CLIENT@@ "
CLIENT_PROTOCOL_VERSION = 1
# diary_generator notes a DeepSeek stand-in writer here (MON-134):
# diaries/.generation/<memory day>/writer.json
DIARY_WRITER_RECORD_NAME = "writer.json"
DIARY_STAND_IN_WRITER = "deepseek_fallback"

MEMORY_DAY_BOUNDARY_HOUR = 3
MEMORY_START_DIRECTORY_NAME = "startup"
MEMORY_START_FILENAME = "memory_start.json"
MEMORY_START_SCHEMA_VERSION = 1
MAX_DIARY_CHARACTERS = 200_000

_TRUE_VALUES = {"1", "true", "yes", "on"}


def _environment(environment: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if environment is None else environment


def is_client_launch(environment: Mapping[str, str] | None = None) -> bool:
    """Return whether the desktop client started this backend."""

    value = str(_environment(environment).get(CLIENT_LAUNCH_ENV, ""))
    return value.strip().lower() in _TRUE_VALUES


def emit_client_event(
    event: str,
    *,
    stream: TextIO | None = None,
    environment: Mapping[str, str] | None = None,
    **payload: Any,
) -> None:
    """Print one protocol line for the desktop client; no-op otherwise."""

    if not is_client_launch(environment):
        return
    message = {"event": event, **payload}
    line = CLIENT_EVENT_PREFIX + json.dumps(message, ensure_ascii=False)
    output = stream if stream is not None else sys.stdout
    output.write(line + "\n")
    output.flush()


def client_stage(stage: str, **payload: Any) -> None:
    """Tell the desktop client which startup stage is running."""

    emit_client_event("stage", stage=stage, **payload)


def context_failure_event(error: BaseException) -> dict[str, str]:
    """The ``reason`` and ``piece`` of a ``fatal`` event for a context that did not start.

    A DLL that cannot be loaded means a runtime piece of the program is damaged or
    missing; any other failure is reported as a failed start of the named part.
    ``piece`` is the part that was starting (``asr``, ``tts``, ``vad``, ...), or
    ``unknown``. Both values are plain strings, as the client requires.
    """

    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain and len(chain) < 8:
        chain.append(current)
        current = current.__cause__ or current.__context__
    dll_failed = any("DLL load failed" in str(item) for item in chain)
    piece = next(
        (str(item.init_piece) for item in chain if getattr(item, "init_piece", None)),
        "unknown",
    )
    return {
        "reason": "runtime_dll_failed" if dll_failed else "context_init_failed",
        "piece": piece,
    }


def server_port_override(
    environment: Mapping[str, str] | None = None,
) -> int | None:
    """Return the port chosen by the desktop client, if any."""

    raw_value = str(_environment(environment).get(SERVER_PORT_ENV, "")).strip()
    if not raw_value:
        return None
    try:
        port = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{SERVER_PORT_ENV} must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"{SERVER_PORT_ENV} is outside the valid port range")
    return port


def tts_api_url_override(
    configured_url: str | None,
    environment: Mapping[str, str] | None = None,
) -> str | None:
    """Return the voice URL chosen by the desktop client, else the config."""

    value = str(_environment(environment).get(TTS_API_URL_ENV, "")).strip()
    return value or configured_url


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


class ClientDiaryReviewer:
    """``input_func`` for ``wait_for_diary_approval`` that talks to the client.

    The first call announces the diary on stdout and then reads commands from
    stdin until the user approves or aborts:

    * ``{"command": "diary_save", "memory_day": D, "text": T}`` saves T;
    * ``{"command": "diary_approve", "memory_day": D, "text": T}`` saves T
      when it differs from the file, then approves;
    * ``{"command": "diary_abort"}`` stops this backend start.

    Saved text is written the same way ``diary_generator.save_diary`` writes
    a new diary (UTF-8, text mode), so edited files keep the usual format.
    """

    def __init__(
        self,
        memory_day: str,
        diary_path: str | Path,
        *,
        kind: str = "latest",
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        environment: Mapping[str, str] | None = None,
        position: Mapping[str, int] | None = None,
    ) -> None:
        date.fromisoformat(memory_day)
        self.memory_day = memory_day
        self.diary_path = Path(diary_path)
        self.kind = kind
        self.position = dict(position or {})
        self._stdin = stdin
        self._stdout = stdout
        self._environment = environment
        self._announced = False

    def _emit(self, event: str, **payload: Any) -> None:
        emit_client_event(
            event,
            stream=self._stdout,
            environment=self._environment,
            memory_day=self.memory_day,
            **payload,
        )

    def _read_diary_text(self) -> str:
        return self.diary_path.read_text(encoding="utf-8")

    def _stand_in_writer(self) -> str | None:
        """``deepseek_fallback`` when DeepSeek wrote this diary, else None."""

        path = (
            self.diary_path.parent
            / ".generation"
            / self.memory_day
            / DIARY_WRITER_RECORD_NAME
        )
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            isinstance(record, dict)
            and record.get("writer") == DIARY_STAND_IN_WRITER
            and record.get("memory_day", self.memory_day) == self.memory_day
        ):
            return DIARY_STAND_IN_WRITER
        return None

    def _announce(self) -> None:
        text = self._read_diary_text()
        writer = self._stand_in_writer()
        self._emit(
            "diary_review",
            kind=self.kind,
            path=str(self.diary_path),
            text=text,
            characters=len(text),
            # Only a stand-in is named, so a normal diary's event is unchanged.
            **({"writer": writer} if writer is not None else {}),
            **self.position,
        )
        self._announced = True

    def _save(self, text: Any) -> bool:
        if not isinstance(text, str):
            self._emit("diary_error", error="text_not_string")
            return False
        normalized = _normalize_newlines(text)
        if not normalized.strip():
            self._emit("diary_error", error="text_empty")
            return False
        if len(normalized) > MAX_DIARY_CHARACTERS:
            self._emit("diary_error", error="text_too_long")
            return False
        try:
            current = self._read_diary_text()
        except (OSError, UnicodeError) as exc:
            self._emit("diary_error", error=f"read_failed:{type(exc).__name__}")
            return False
        if _normalize_newlines(current) == normalized:
            self._emit("diary_saved", changed=False)
            return True
        temporary = self.diary_path.with_name(
            f".{self.diary_path.name}.{uuid.uuid4().hex[:12]}.tmp"
        )
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(normalized)
            os.replace(temporary, self.diary_path)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            self._emit("diary_error", error=f"write_failed:{type(exc).__name__}")
            return False
        logger.info(f"[日记验收] {self.memory_day} 的日记已在客户端里修改并保存")
        self._emit(
            "diary_saved",
            changed=True,
            sha256=_sha256_file(self.diary_path),
            characters=len(normalized),
        )
        return True

    def __call__(self, prompt: str) -> str:
        del prompt  # The client shows its own screen.
        if not self._announced:
            self._announce()
        reader = self._stdin if self._stdin is not None else sys.stdin
        while True:
            line = reader.readline()
            if line == "":
                raise EOFError("client_stdin_closed")
            line = line.strip()
            if not line:
                continue
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                self._emit("diary_error", error="invalid_json")
                continue
            if not isinstance(command, dict):
                self._emit("diary_error", error="command_not_object")
                continue
            name = command.get("command")
            if name == "diary_abort":
                return "abort"
            if name not in {"diary_save", "diary_approve"}:
                self._emit("diary_error", error="unknown_command")
                continue
            if command.get("memory_day") != self.memory_day:
                self._emit("diary_error", error="memory_day_mismatch")
                continue
            if name == "diary_save":
                self._save(command.get("text"))
                continue
            if "text" in command and not self._save(command.get("text")):
                continue
            return "approve"


def diary_review_options(
    memory_day: str,
    diary_path: str | Path,
    *,
    kind: str = "latest",
    environment: Mapping[str, str] | None = None,
    position: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Extra ``wait_for_diary_approval`` arguments for the current mode.

    Outside client mode this is empty, so the call stays exactly as before.
    """

    if not is_client_launch(environment):
        return {}
    return {
        "input_func": ClientDiaryReviewer(
            memory_day,
            diary_path,
            kind=kind,
            environment=environment,
            position=position,
        )
    }


def diary_review_positions(
    history_root: str | Path,
    days: Iterable[date],
    first_memory_day: date | None = None,
    *,
    environment: Mapping[str, str] | None = None,
) -> dict[date, dict[str, int]]:
    """Number the diaries this start will ask about ("2 of 5" on screen).

    ``days`` are those it will go through, in order.  A day whose diary cannot
    be written is never asked about, so its number is then skipped.
    """

    if not is_client_launch(environment):
        return {}
    from .memory.diary_review import diary_approval_status

    waiting = []
    for day in days:
        if first_memory_day is not None and day < first_memory_day:
            continue
        diary = Path(history_root) / "diaries" / f"diary_{day.isoformat()}.txt"
        try:
            status = diary_approval_status(history_root, day.isoformat(), diary)
        except OSError:
            return {}  # Only the numbering is lost; the reviews go on as usual.
        if status not in {"approved", "changed"}:
            waiting.append(day)
    return {
        day: {"index": index, "total": len(waiting)}
        for index, day in enumerate(waiting, start=1)
    }


def notify_diary_approved(memory_day: str, approval: Mapping[str, Any]) -> None:
    """Tell the client a diary review finished (no-op outside client mode)."""

    emit_client_event(
        "diary_approved",
        memory_day=memory_day,
        status=str(approval.get("status", "")),
    )


def memory_day_for(moment: datetime) -> date:
    """Rinne's memory day: it changes at 03:00, like the diary pipeline."""

    return (moment - timedelta(hours=MEMORY_DAY_BOUNDARY_HOUR)).date()


def memory_start_path(history_root: str | Path) -> Path:
    return Path(history_root) / MEMORY_START_DIRECTORY_NAME / MEMORY_START_FILENAME


def _history_has_content(history_root: Path) -> bool:
    """True when any chat file or diary exists (live or archived)."""

    if not history_root.is_dir():
        return False
    if any(history_root.glob("*.json")):
        return True
    if any((history_root / "past_history").glob("*.json")):
        return True
    return any((history_root / "diaries").glob("diary_*.txt"))


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid.uuid4().hex[:12]}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def resolve_memory_start_day(
    history_root: str | Path,
    now: datetime,
    *,
    environment: Mapping[str, str] | None = None,
) -> date | None:
    """Return the first memory day that may get a diary, or ``None``.

    A recorded start day is always honoured. A new one is written only in
    client mode and only when the history has no chat file and no diary yet,
    so existing users (including the private setup) never get one.
    """

    root = Path(history_root)
    marker = memory_start_path(root)
    if marker.is_file():
        try:
            value = json.loads(marker.read_text(encoding="utf-8"))
            return date.fromisoformat(str(value["first_memory_day"]))
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                f"[记忆生成] 新用户起始日文件无法读取，按老用户处理：{type(exc).__name__}"
            )
            return None
    if not is_client_launch(environment):
        return None
    if _history_has_content(root):
        return None
    first_day = memory_day_for(now)
    _write_json_atomic(
        marker,
        {
            "schema_version": MEMORY_START_SCHEMA_VERSION,
            "first_memory_day": first_day.isoformat(),
            "created_at": now.astimezone().isoformat(timespec="seconds"),
            "reason": "no_chat_or_diary_at_first_client_start",
        },
    )
    logger.info(
        f"[记忆生成] 第一次启动，还没有聊天记录：从 {first_day} 开始记日记，"
        "之前的日子不写。"
    )
    return first_day


__all__ = [
    "CLIENT_EVENT_PREFIX",
    "CLIENT_LAUNCH_ENV",
    "CLIENT_PROTOCOL_VERSION",
    "ClientDiaryReviewer",
    "MEMORY_START_FILENAME",
    "SERVER_PORT_ENV",
    "TTS_API_URL_ENV",
    "client_stage",
    "diary_review_options",
    "diary_review_positions",
    "emit_client_event",
    "is_client_launch",
    "memory_day_for",
    "memory_start_path",
    "notify_diary_approved",
    "resolve_memory_start_day",
    "server_port_override",
    "tts_api_url_override",
]
