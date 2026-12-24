"""Connects the timed reminders to the desktop pet and to private QQ."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from ..data_paths import character_history_root

_running: dict[str, tuple[Any, asyncio.Task]] = {}
_qq: dict[str, Any] = {}  # by character: the QQ process has no pet connection


def _away() -> bool:
    """The pet is closed to the tray: 用户 is out, as private QQ also reads it."""

    try:
        from integrations.astrbot_plugin_rinne_private.desktop_visibility import (
            desktop_visible,
        )

        return not desktop_visible()
    except Exception:  # noqa: BLE001 - unknown means here
        return False


def _build(context, project_root: Path, **speaking):
    from .judge import AgreementJudge
    from .service import ReminderService
    from .store import ReminderStore

    return ReminderService(
        store=ReminderStore(character_history_root(context.character_config.conf_uid)),
        judge=AgreementJudge.from_config(project_root / "conf.yaml"),
        **speaking,
    )


def build_service(handler, websocket, client_uid: str, context, project_root: Path):
    async def start_turn(text: str):
        # The same kind of turn “陪看” starts: an ordinary reply of hers, with
        # the program's own words left out of the history.
        await handler._handle_conversation_trigger(
            websocket,
            client_uid,
            {"type": "watch-together-turn", "text": text, "kind": "timed_reminder"},
        )

    return _build(
        context,
        project_root,
        client_uid=client_uid,
        start_turn=start_turn,
        conversation_tasks=handler.current_conversation_tasks,
        away=_away,
    )


def enabled(context) -> bool:
    try:
        character = context.character_config
        settings = character.agent_config.agent_settings.basic_memory_agent
    except AttributeError:
        return False
    # The time words, the card line and the questions to the 4B are Chinese only so far.
    return (
        getattr(settings, "timed_reminder_enabled", False) is True
        and getattr(character, "reply_language", "zh") == "zh"
    )


def qq_service(context):
    """Private QQ's side of the shared list, or None when it is off."""

    if not enabled(context):
        return None
    uid = context.character_config.conf_uid
    if uid not in _qq:
        _qq[uid] = _build(
            context, Path.cwd(), client_uid="qq", start_turn=None, conversation_tasks={}
        )
    return _qq[uid]


def card_instruction(context, metadata: dict, instruction: str, now: datetime) -> str:
    """Her scene card instruction, with the agreed times on a line of its own."""

    if metadata.get("skip_history") or not enabled(context):
        return instruction
    try:
        from .card import with_call_line
        from .store import ReminderStore

        root = character_history_root(context.character_config.conf_uid)
        items = [item for item in ReminderStore(root).load() if item.due > now]
        text = with_call_line(instruction, items, now)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[定时提醒] 这轮没给她看单子：{}", type(exc).__name__)
        return instruction
    metadata["_reminders_shown"] = [item.due.isoformat() for item in items]
    return text


async def start_for_connection(
    handler, websocket, client_uid: str, context, *, project_root: Path | None = None
):
    # Whatever goes wrong here, Rinne's own connection must still open.
    try:
        if _running or not enabled(context):
            return None
        root = Path(project_root or Path.cwd()).resolve()
        service = build_service(handler, websocket, client_uid, context, root)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[定时提醒] 没能准备好：{}", type(exc).__name__)
        return None
    _running[client_uid] = (service, asyncio.create_task(service.run()))
    logger.info("[定时提醒] 准备好了，记着 {} 个时间", len(service.pending))
    return service


async def stop_for_connection(client_uid: str) -> None:
    entry = _running.pop(client_uid, None)
    if entry is None:
        return
    service, task = entry
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await service.stop()


def recording(client_uid: str, on: bool) -> None:
    entry = _running.get(client_uid)
    if entry is not None:
        entry[0].recording(on)


def turn_finished(
    context, client_uid: str, metadata: dict, user: str, reply: str, at: str
) -> None:
    """Called after every desktop or QQ turn, also one that was interrupted."""

    if not user.strip() or metadata.get("skip_history"):
        return
    try:
        if metadata.get("source_channel", "desktop") == "qq":
            service = qq_service(context)
        else:
            service = _running.get(client_uid, (None,))[0]
        if service is not None:
            service.exchange(
                user,
                reply,
                datetime.fromisoformat(at).astimezone(),
                metadata.get("_scene_card_new"),
                metadata.get("_reminders_shown"),
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[定时提醒] 这轮没听到：{}", type(exc).__name__)
