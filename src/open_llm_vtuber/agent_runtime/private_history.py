"""Logical QQ chat sessions backed by Rinne's canonical history JSON files."""

from __future__ import annotations

import json
import os
import copy
from contextlib import contextmanager
from uuid import uuid4
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from ..chat_history_manager import create_new_history, update_metadate, _get_safe_history_path
from ..data_paths import character_history_root


PRIVATE_HISTORY_CHANNEL = "qq_private"
PRIVATE_HISTORY_VERSION = 1


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def _history_file_lock(path: Path):
    """Independent cross-process lock for proactive history transactions."""
    lock_path = path.with_name(path.name + ".proactive.lock")
    with lock_path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class PrivateHistorySessionManager:
    """Open, resume, and close one QQ-only history file for a text context."""

    def __init__(self, context: Any) -> None:
        self._context = context

    @property
    def conf_uid(self) -> str:
        character_config = getattr(self._context, "character_config", None)
        return str(getattr(character_config, "conf_uid", "") or "").strip()

    @property
    def history_uid(self) -> str:
        return str(getattr(self._context, "history_uid", "") or "").strip()

    def resume_latest_open(self) -> str:
        """Resume the newest unclosed QQ session after a backend restart."""

        conf_uid = self.conf_uid
        if not conf_uid:
            return ""
        root = character_history_root(conf_uid)
        if not root.is_dir():
            return ""
        try:
            candidates = sorted(
                root.glob("*.json"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return ""
        for path in candidates:
            metadata = self._read_metadata(path)
            if (
                metadata.get("source_channel") == PRIVATE_HISTORY_CHANNEL
                and metadata.get("session_status") == "open"
            ):
                self._context.history_uid = path.stem
                logger.info("[私人QQ桥接] 已恢复未结束的 QQ 聊天记录")
                return path.stem
        return ""

    def ensure_open(self, *, atomic: bool = False) -> str:
        """Create a QQ history lazily when the first `over` is submitted."""

        current = self.history_uid
        if current:
            return current
        conf_uid = self.conf_uid
        if not conf_uid:
            raise RuntimeError("private QQ history has no character conf_uid")
        if atomic:
            history_uid = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid4().hex}"
            path = Path(_get_safe_history_path(conf_uid, history_uid))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
            now = _now_iso()
            payload = [{
                "role": "metadata", "timestamp": now,
                "source_channel": PRIVATE_HISTORY_CHANNEL,
                "session_version": PRIVATE_HISTORY_VERSION,
                "session_status": "open", "started_at": now,
            }]
            try:
                with temporary.open("x", encoding="utf-8", newline="") as stream:
                    json.dump(payload, stream, ensure_ascii=False, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            self._context.history_uid = history_uid
            return history_uid
        history_uid = create_new_history(conf_uid)
        if not history_uid:
            raise RuntimeError("private QQ history could not be created")
        if not update_metadate(
            conf_uid,
            history_uid,
            {
                "source_channel": PRIVATE_HISTORY_CHANNEL,
                "session_version": PRIVATE_HISTORY_VERSION,
                "session_status": "open",
                "started_at": _now_iso(),
            },
        ):
            raise RuntimeError("private QQ history metadata could not be written")
        self._context.history_uid = history_uid
        logger.info("[私人QQ桥接] 已开始新的 QQ 聊天记录")
        return history_uid

    def commit_assistant(self, raw_text: str, *, draft_id: str) -> dict[str, Any] | None:
        """Publish one proactive reply atomically; corrupt history is never reset.

        Returns a handle for ``retract_assistant`` (None if nothing new was added).
        """
        agent = getattr(self._context, "agent_engine", None)
        if not callable(getattr(agent, "_add_message", None)):
            raise RuntimeError("private QQ assistant memory is unavailable")
        previous_uid = self.history_uid
        history_uid = self.ensure_open(atomic=True)
        path = Path(_get_safe_history_path(self.conf_uid, history_uid))
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        snapshot = {
            key: copy.deepcopy(getattr(agent, key))
            for key in ("_memory", "_last_ai_message_texts")
            if hasattr(agent, key)
        }
        missing = object()
        old_metadata = getattr(agent, "_active_scene_metadata", missing)
        memory_before = len(getattr(agent, "_memory", None) or [])
        try:
            with _history_file_lock(path):
                original = path.read_bytes()
                payload = json.loads(original.decode("utf-8"))
                if (not isinstance(payload, list) or not payload
                        or not isinstance(payload[0], dict)
                        or payload[0].get("role") != "metadata"
                        or any(not isinstance(row, dict) for row in payload)):
                    raise RuntimeError("invalid private QQ history")
                if any(row.get("qq_proactive_draft_id") == draft_id for row in payload):
                    return None
                config = self._context.character_config
                item = {
                    "role": "ai", "timestamp": _now_iso(), "content": raw_text,
                    "qq_proactive_draft_id": draft_id,
                }
                for key, source in (("name", "character_name"), ("avatar", "avatar")):
                    value = getattr(config, source, None)
                    if value is not None:
                        item[key] = value
                payload.append(item)
                # A private QQ context prevents sticker sanitization from losing
                # the marker; no shared scene state is prepared or updated.
                agent._active_scene_metadata = {"source_channel": "qq"}
                agent._add_message(raw_text, "assistant")
                with temporary.open("x", encoding="utf-8", newline="") as stream:
                    json.dump(payload, stream, ensure_ascii=False, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                if path.read_bytes() != original:
                    raise RuntimeError("private QQ history changed concurrently")
                os.replace(temporary, path)
                memory = getattr(agent, "_memory", None)
                if isinstance(memory, list) and len(memory) > memory_before:
                    return {"memory_entry": memory[-1]}
                return {"memory_entry": None}
        except BaseException:
            for key, value in snapshot.items():
                setattr(agent, key, value)
            if not previous_uid:
                # Only this newly-created empty session may be removed.
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if len(data) == 1 and data[0].get("role") == "metadata":
                        path.unlink()
                        self._context.history_uid = ""
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            raise
        finally:
            if old_metadata is missing:
                if hasattr(agent, "_active_scene_metadata"):
                    delattr(agent, "_active_scene_metadata")
            else:
                agent._active_scene_metadata = old_metadata
            temporary.unlink(missing_ok=True)

    def retract_assistant(self, draft_id: str, *, memory_entry: Any = None) -> bool:
        """Take back one committed proactive reply that never reached QQ.

        Only an ``ai`` row carrying this ``draft_id`` is removed; repeating the call
        is harmless.  If that leaves a session holding nothing but its own metadata
        (this reply was its only content), the empty file is removed, as
        ``commit_assistant`` already does when its own write fails.
        """
        agent = getattr(self._context, "agent_engine", None)
        history_uid = self.history_uid
        removed = False
        if history_uid:
            path = Path(_get_safe_history_path(self.conf_uid, history_uid))
            temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
            try:
                with _history_file_lock(path):
                    try:
                        original = path.read_bytes()
                    except FileNotFoundError:
                        original = None
                    if original is not None:
                        payload = json.loads(original.decode("utf-8"))
                        if (not isinstance(payload, list) or not payload
                                or not isinstance(payload[0], dict)
                                or payload[0].get("role") != "metadata"
                                or any(not isinstance(row, dict) for row in payload)):
                            raise RuntimeError("invalid private QQ history")
                        kept = [
                            row for row in payload
                            if not (row.get("role") == "ai"
                                    and row.get("qq_proactive_draft_id") == draft_id)
                        ]
                        removed = len(kept) != len(payload)
                        if removed and len(kept) == 1:
                            path.unlink()
                            self._context.history_uid = ""
                        elif removed:
                            with temporary.open("x", encoding="utf-8", newline="") as stream:
                                json.dump(kept, stream, ensure_ascii=False, indent=2)
                                stream.flush()
                                os.fsync(stream.fileno())
                            if path.read_bytes() != original:
                                raise RuntimeError("private QQ history changed concurrently")
                            os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        self._forget_memory(agent, memory_entry)
        return removed

    @staticmethod
    def _forget_memory(agent: Any, entry: Any) -> None:
        """Drop the retracted reply from the live conversation, matched by identity."""
        if entry is None:
            return
        memory = getattr(agent, "_memory", None)
        if isinstance(memory, list):
            for index in range(len(memory) - 1, -1, -1):
                if memory[index] is entry:
                    del memory[index]
                    break
        texts = getattr(agent, "_last_ai_message_texts", None)
        content = entry.get("content") if isinstance(entry, dict) else None
        if isinstance(texts, list) and texts and content is not None and texts[-1] == content:
            texts.pop()

    def close(self, *, reason: str) -> bool:
        """Seal the current JSON; the next submitted turn opens a new one."""

        history_uid = self.history_uid
        conf_uid = self.conf_uid
        if not history_uid or not conf_uid:
            return False
        if not update_metadate(
            conf_uid,
            history_uid,
            {
                "session_status": "closed",
                "ended_at": _now_iso(),
                "end_reason": reason,
            },
        ):
            raise RuntimeError("private QQ history could not be closed")
        self._context.history_uid = ""
        logger.info("[私人QQ桥接] 当前 QQ 聊天记录已封存")
        return True

    @staticmethod
    def _read_metadata(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}
        if not isinstance(payload, list) or not payload:
            return {}
        first = payload[0]
        if not isinstance(first, dict) or first.get("role") != "metadata":
            return {}
        return first


__all__ = [
    "PRIVATE_HISTORY_CHANNEL",
    "PRIVATE_HISTORY_VERSION",
    "PrivateHistorySessionManager",
]
