"""Connects her calendar to a turn: what she is shown, what she writes back."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from loguru import logger

from ..data_paths import character_history_root

CONTEXT_KEY = "own_calendar_context"
_ASKED = "_calendar_line_asked"


def enabled(context) -> bool:
    try:
        character = context.character_config
        settings = character.agent_config.agent_settings.basic_memory_agent
    except AttributeError:
        return False
    # The line on her card and the way she writes days are Chinese only so far.
    return (
        getattr(settings, "own_calendar_enabled", False) is True
        and getattr(character, "reply_language", "zh") == "zh"
    )


def _book(context):
    from .book import CalendarBook

    return CalendarBook(character_history_root(context.character_config.conf_uid))


def calendar_context(context, now: datetime) -> str | None:
    """The days around today, as she has them; None when the calendar is off."""

    if not enabled(context):
        return None
    try:
        from .book import calendar_text
        from .google import copy_in_background

        book = _book(context)
        conf = Path(__file__).resolve().parents[3] / "conf.yaml"
        # Usually done in half a second; if not, it shows from the next turn on.
        copy_in_background(book, now, conf, wait=2.0)
        return calendar_text(book.load(), now) + _routine(book, now, conf)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[她的日历] 这轮没给她看：{}", type(exc).__name__)
        return None


def _routine(book, now: datetime, conf: Path) -> str:
    """His usual day, under her calendar; nothing while she has not gathered one."""

    try:
        from .routine import RoutineNotes, gather_in_background, routine_text

        notes = RoutineNotes(book.directory.parent)
        gather_in_background(notes, now, conf)
        text = routine_text(notes.load(), now)
        return f"\n{text}" if text else ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("[他的作息] 这轮没给她看：{}", type(exc).__name__)
        return ""


def card_instruction(context, metadata: dict, instruction: str, now: datetime) -> str:
    """Her scene card instruction, with a line for what goes into her calendar."""

    if metadata.get("skip_history") or not enabled(context):
        return instruction
    try:
        from .book import with_calendar_line

        text = with_calendar_line(instruction, now)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[她的日历] 这轮卡片没加那一行：{}", type(exc).__name__)
        return instruction
    metadata[_ASKED] = text != instruction
    return text


def turn_finished(context, metadata: dict, at: str) -> None:
    """Called after every desktop or QQ turn: write in what she noted."""

    if not metadata.get(_ASKED):
        return
    try:
        from ..conversations.attention_slot import split_calendar_line
        from .book import apply_changes, read_calendar_line

        card = metadata.get("_scene_card_new")
        line = split_calendar_line(card) if card else None
        now = datetime.fromisoformat(at).astimezone()
        changes = read_calendar_line(line, now)
        if changes is None:
            if line is not None:
                logger.info("[她的日历] 她写的那一行没看懂，这轮不改")
            return
        if not changes:
            return
        book = _book(context)
        entries = book.load()
        noted, crossed = apply_changes(entries, changes, now)
        if noted or crossed:
            book.save(entries, now)
            logger.info("[她的日历] 她记了 {} 件，划掉 {} 件", noted, crossed)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[她的日历] 这轮没记上：{}", type(exc).__name__)
