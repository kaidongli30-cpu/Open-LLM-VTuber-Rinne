"""Starts and stops listening together for the desktop pet's connection."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
from typing import Any

from loguru import logger

from ..chat_history_manager import store_message
from ..data_paths import character_history_root
from ..video_analysis import settings_from_character_config
from ..watch_together import hooks
from . import autostart
from .listener import DAILY_CAP_RMB, DAILY_CAP_USD
from .programs import ensure_ffmpeg, recorder_running
from .switch import (
    available,
    consent,
    is_on,
    listen_enabled,
    music_folder,
    recorder_config,
    set_on,
    together_folder,
)

BRAIN_TIMEOUT_SECONDS = 80.0
MUSIC_LEVEL = 0.3  # of its own volume, while she speaks (about 10 dB down)
STARTUP_LINK = "Microsoft/Windows/Start Menu/Programs/Startup/凛祢听歌.lnk"

_running: dict[str, tuple[Any, asyncio.Task]] = {}
_leftover_tick_checked = False  # Once per backend process (MON-349).


def build_service(handler, websocket, client_uid: str, context, project_root: Path):
    from ..message_handler import message_handler
    from ..watch_together.brain import ChatBackground, WatchBrain, make_relay_llm
    from ..watch_together.perception import GeminiClient
    from ..watch_together.speaker import LineSpeaker
    from .companion import ListenService
    from .ear import Ear
    from .judge import make_judge
    from .library import Library
    from .listener import ListenLedger, Listener
    from .store import TogetherStore
    from .volume import Quieter

    character = context.character_config
    language = getattr(character, "reply_language", "zh")
    music = music_folder(project_root)
    folder = together_folder(music)
    ledger = ListenLedger(
        folder / "usage.jsonl", DAILY_CAP_RMB, daily_cap_usd=DAILY_CAP_USD
    )
    media = settings_from_character_config(character)

    async def wait_playback(timeout: float):
        return await message_handler.wait_for_response(
            client_uid, "frontend-playback-complete", timeout=timeout
        )

    def store_chat(text: str) -> None:
        if context.history_uid:
            store_message(
                conf_uid=character.conf_uid, history_uid=context.history_uid,
                role="ai", content=text, name=character.character_name,
                avatar=character.avatar,
            )
        add = getattr(context.agent_engine, "_add_message", None)
        if callable(add):
            add(text, "assistant")

    def film_on() -> bool:
        return getattr(hooks.get(client_uid), "session", None) is not None

    judge = make_judge(recorder_config(project_root), music)
    if not ensure_ffmpeg():
        logger.warning("[陪听] 找不到 ffmpeg，听不了歌")
    return ListenService(
        client_uid=client_uid,
        library=Library(music),
        store=TogetherStore(folder),
        ear=Ear(),
        listener=Listener(GeminiClient(media), media.model, ledger, language),
        judge=judge,
        brain=WatchBrain(
            context.agent_engine,
            make_relay_llm(character.agent_config),
            background=ChatBackground(character, character_history_root(character.conf_uid)),
            ledger=ledger,
            timeout_seconds=BRAIN_TIMEOUT_SECONDS,
        ),
        speaker=LineSpeaker(
            live2d_model=context.live2d_model,
            tts_engine=context.tts_engine,
            translate_engine=context.translate_engine,
            tts_preprocessor_config=character.tts_preprocessor_config,
            character_name=character.character_name,
            avatar=character.avatar,
        ),
        send=websocket.send_text,
        wait_playback=wait_playback,
        conversation_tasks=handler.current_conversation_tasks,
        store_chat=store_chat,
        film_on=film_on,
        quieter=Quieter(folder / "音量.json", MUSIC_LEVEL),
        language=language,
    )


def allowed(enabled: bool, root: Path) -> bool:
    """The switch is on, and the user agreed (or set the recorder up by hand).

    The backend checks this itself: a ticked box alone records nothing.
    """

    return bool(enabled) and (
        autostart.hand_managed() or bool(consent(music_folder(root)))
    )


def _follow_switch(wanted: bool, root: Path) -> None:
    """Keep the startup entry in step: after a move, or a hand-edited conf."""

    if autostart.hand_managed():
        return
    if wanted:
        autostart.ensure(root)
    else:
        autostart.remove()


def _clear_leftover_tick(music: Path) -> None:
    """Untick "陪听" when the first service of this backend process is built.

    Closing the pet ends the backend, so that is the pet being opened again. A
    reconnect inside the same process keeps the tick.
    """

    global _leftover_tick_checked
    if _leftover_tick_checked:
        return
    _leftover_tick_checked = True
    if not is_on(music):
        return
    try:
        set_on(music, False)
    except OSError as exc:
        logger.warning("[陪听] 上次留下的勾没能清掉：{}", type(exc).__name__)
        return
    logger.info("[陪听] 桌宠重开，上次留下的勾清掉了")


async def start_for_connection(
    handler, websocket, client_uid: str, context, *, project_root: Path | None = None
):
    """The running service, or None. It does nothing until “陪听” is ticked."""

    # Whatever goes wrong here, Rinne's own connection must still open.
    try:
        character = getattr(context, "character_config", None)
        if _running:
            return None
        root = Path(project_root or Path.cwd()).resolve()
        if not available(root):
            return None
        agent_config = getattr(character, "agent_config", None)
        if getattr(agent_config, "media_analysis", None) is None:
            return None  # nothing says on or off: leave things as they are
        wanted = allowed(listen_enabled(agent_config), root)
        await asyncio.to_thread(_follow_switch, wanted, root)
        if not wanted:
            return None
        service = build_service(handler, websocket, client_uid, context, root)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪听] 没能准备好：{}", type(exc).__name__)
        return None
    # Before the menu or the service's first read of the file can see it.
    _clear_leftover_tick(music_folder(root))
    hooks.register_listening(client_uid, service)
    _running[client_uid] = (service, asyncio.create_task(service.run()))
    logger.info("[陪听] 准备好了，等右键“陪听”打勾")
    try:
        await asyncio.to_thread(_wake_recorder)
    except OSError as exc:
        logger.warning("[陪听] 录音小程序没打开：{}", type(exc).__name__)
    return service


def menu_message(websocket, client_uid: str, context, message: dict) -> None:
    """A click in the right-click menu; the next menu shows how it went."""

    from ..settings_api import local_refusal_reason

    service = hooks.listening_service(client_uid)
    proxy = getattr(getattr(context, "system_config", None), "enable_proxy", False)
    if service is None or proxy or local_refusal_reason(websocket) is not None:
        return
    try:
        if isinstance(message.get("listening"), bool):
            service.tick_menu(message["listening"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪听] 右键菜单这次没办成：{}", type(exc).__name__)


def _wake_recorder() -> None:
    """A recorder set up by hand: nobody should have to remember to start it.

    Only where it starts with Windows; opened by Explorer, so that it stays
    when Rinne closes.
    """

    link = Path(os.environ.get("APPDATA", "")) / STARTUP_LINK
    if link.is_file() and not recorder_running():
        subprocess.Popen(["explorer.exe", str(link)])
        logger.info("[陪听] 录音小程序没开着，把它打开了")


async def stop_all() -> None:
    """The switch was turned off: stop listening now, not at the next start."""

    for client_uid in list(_running):
        await stop_for_connection(client_uid)


async def stop_for_connection(client_uid: str) -> None:
    entry = _running.pop(client_uid, None)
    if entry is None:
        return
    service, task = entry
    hooks.unregister_listening(client_uid, service)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    try:
        await service.stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪听] 停下时出错：{}", type(exc).__name__)
