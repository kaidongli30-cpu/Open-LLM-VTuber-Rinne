"""Starts and stops the watch-together service for a desktop connection (MON-98).

Only desktop pet connections get it (QQ and the other text channels never
do), and only one connection at a time: two would talk over the same film.
A failure here only logs a line; the connection itself always goes on.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

from loguru import logger

from ..data_paths import character_history_root, cache_root
from ..video_analysis import settings_from_character_config as watch_gemini_settings
from . import hooks
from .diagnostics import CHECK_TIMEOUT_SECONDS, watch_notice
from .settings import WatchSettings, watch_enabled
from .state import read_watching, watch_root, write_watching

# The 45-second picture copies live in the backend's cache folder, which is
# emptied whenever the backend exits; each copy is deleted after use anyway.
PROXY_DIR_NAME = "watch_together_proxy"
SUMMARY_MAX_OUTPUT_TOKENS = 2048

_running: dict[str, tuple[Any, asyncio.Task]] = {}
_menu_checks: dict[str, asyncio.Task] = {}
_leftover_tick_checked = False  # Once per backend process (MON-349).
LEGACY_MENU_CHECK_SECONDS = 4.0


def summarizer(gemini, model: str, ledger, *, language: object = "zh"):
    """The text-only request that condenses what was watched (decision 22)."""

    from .perception import GeminiError
    from .prompts import summary_prompt
    from .usage import Price, gemini_usage_tokens, meter_of

    meter = meter_of(gemini)

    async def summarize(summaries: list[str]) -> str | None:
        if not summaries or meter.over_cap(ledger, model):
            return None
        text = summary_prompt(language) + "\n" + "\n".join(summaries)
        started = time.perf_counter()
        try:
            reply = await gemini.generate(
                model, [{"text": text}], max_output_tokens=SUMMARY_MAX_OUTPUT_TOKENS
            )
        except GeminiError as exc:
            used_in, used_out = gemini_usage_tokens(exc.usage)
            if exc.usage:
                price, estimated = meter.cost(model, used_in, used_out), False
            elif exc.maybe_charged:
                price, estimated = meter.worst(model), True
            else:
                price, estimated = Price(), False
            ledger.record(
                kind="summary",
                model=model,
                route=meter.route,
                rmb=price.rmb,
                usd=price.usd,
                tokens=dict(prompt=used_in, output=used_out),
                seconds=time.perf_counter() - started,
                result=exc.code,
                estimated=estimated,
            )
            return None
        used_in, used_out = gemini_usage_tokens(reply.usage)
        if reply.usage:
            price, estimated = meter.cost(model, used_in, used_out), False
        else:
            price, estimated = meter.worst(model), True
        ledger.record(
            kind="summary",
            model=model,
            route=meter.route,
            rmb=price.rmb,
            usd=price.usd,
            tokens=dict(prompt=used_in, output=used_out),
            seconds=reply.seconds,
            result="ok" if reply.text.strip() else "empty",
            estimated=estimated,
        )
        return reply.text.strip() or None

    return summarize


def speech_parts(project_root: Path):
    """Silero from the project (no new dependency); without it, no gap search."""

    from .speech import SileroSpeechFinder, default_model_path, extract_pcm

    try:
        return SileroSpeechFinder(default_model_path(project_root)), extract_pcm, ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪看] 找人声用不了，不找台词空隙：{}", type(exc).__name__)
        return None, None, f"silero_unavailable:{type(exc).__name__}"


def perceiver_factory(settings, *, model, gemini, cache, ledger, proxy_dir, project_root):
    """``make_perceiver`` with the settings; the rehearsal tool uses it too."""

    from .perception import Perceiver

    finder, extractor, speech_reason = speech_parts(project_root)

    def make_perceiver(video):
        return Perceiver(
            video,
            gemini=gemini,
            cache=cache,
            ledger=ledger,
            model=model,
            proxy_dir=proxy_dir,
            speech_finder=finder,
            audio_extractor=extractor,
            speech_unavailable_reason=speech_reason,
            slice_seconds=settings.segment_seconds,
            look_ahead_seconds=settings.look_ahead_seconds,
        )

    return make_perceiver


def build_service(handler, websocket, client_uid: str, context, settings, project_root):
    from ..chat_history_manager import store_message
    from ..message_handler import message_handler
    from .brain import ChatBackground, WatchBrain, make_relay_llm
    from .diagnostics import check_gemini
    from .perception import GeminiClient, PerceptionCache
    from .potplayer import PotPlayerClient
    from .service import WatchService
    from .speaker import LineSpeaker
    from .usage import UsageLedger, meter_of

    character = context.character_config
    language = getattr(character, "reply_language", "zh")
    # The same root a desktop chat turn uses (RINNE_DATA_ROOT when set).
    history_root = character_history_root(character.conf_uid)
    absolute_root = Path(history_root)
    if not absolute_root.is_absolute():
        absolute_root = project_root / absolute_root
    watch_dir = watch_root(absolute_root)
    ledger = UsageLedger(
        watch_dir / "usage.jsonl",
        settings.daily_cap_rmb,
        daily_cap_usd=settings.daily_cap_usd,
    )
    media = watch_gemini_settings(character)
    gemini = GeminiClient(media)
    make_perceiver = perceiver_factory(
        settings,
        model=media.model,
        gemini=gemini,
        cache=PerceptionCache(watch_dir / "perception_cache", language=language),
        ledger=ledger,
        proxy_dir=project_root / cache_root() / PROXY_DIR_NAME,
        project_root=project_root,
    )
    brain = WatchBrain(
        context.agent_engine,
        make_relay_llm(character.agent_config),
        background=ChatBackground(character, history_root),
        ledger=ledger,
        timeout_seconds=settings.brain_timeout_seconds,
    )
    speaker = LineSpeaker(
        live2d_model=context.live2d_model,
        tts_engine=context.tts_engine,
        translate_engine=context.translate_engine,
        tts_preprocessor_config=character.tts_preprocessor_config,
        character_name=character.character_name,
        avatar=character.avatar,
    )

    async def wait_playback(timeout: float):
        return await message_handler.wait_for_response(
            client_uid, "frontend-playback-complete", timeout=timeout
        )

    def store_chat(text: str) -> None:
        if context.history_uid:
            store_message(
                conf_uid=character.conf_uid,
                history_uid=context.history_uid,
                role="ai",
                content=text,
                name=character.character_name,
                avatar=character.avatar,
            )
        add = getattr(context.agent_engine, "_add_message", None)
        if callable(add):
            add(text, "assistant")

    return WatchService(
        client_uid=client_uid,
        settings=settings,
        gemini_model=media.model,
        check_connection=partial(check_gemini, gemini, media.model),
        watch_dir=watch_dir,
        player=PotPlayerClient(),
        make_perceiver=make_perceiver,
        brain=brain,
        speaker=speaker,
        send=websocket.send_text,
        wait_playback=wait_playback,
        conversation_tasks=handler.current_conversation_tasks,
        store_chat=store_chat,
        summarize=summarizer(
            gemini, media.model, ledger, language=language
        ),
        ledger=ledger,
        language=language,
        meter=meter_of(gemini),
    )


def _clear_leftover_tick(state_file) -> None:
    """Untick "陪看" when the first service of this backend process is built.

    Closing the pet ends the backend, so that is the pet being opened again. A
    reconnect inside the same process keeps the tick.
    """

    global _leftover_tick_checked
    if _leftover_tick_checked or state_file is None:
        return
    _leftover_tick_checked = True
    if not read_watching(state_file):
        return
    try:
        write_watching(state_file, False, datetime.now().astimezone())
    except OSError as exc:
        logger.warning("[陪看] 上次留下的勾没能清掉：{}", type(exc).__name__)
        return
    logger.info("[陪看] 桌宠重开，上次留下的勾清掉了")


async def start_for_connection(
    handler, websocket, client_uid: str, context, *, project_root: Path | None = None
):
    """The running service, or None when the mode is off or cannot start."""

    agent_config = getattr(context.character_config, "agent_config", None)
    if not watch_enabled(agent_config):
        return None
    settings = WatchSettings.from_config(getattr(agent_config, "watch_together", None))
    if _running:
        logger.info("[陪看] 已有一个桌宠连接在陪看，这个连接不陪看")
        return None
    try:
        service = build_service(
            handler,
            websocket,
            client_uid,
            context,
            settings,
            Path(project_root or Path.cwd()).resolve(),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[陪看] 没能启动陪看：{}", getattr(exc, "code", type(exc).__name__)
        )
        return None
    # Before the menu or the service's first read of the file can see it.
    _clear_leftover_tick(getattr(service, "state_file", None))
    hooks.register(client_uid, service)
    _running[client_uid] = (service, asyncio.create_task(service.run()))
    logger.info("[陪看] 陪看已就绪，等右键“陪看”打勾")
    return service


async def stop_for_connection(client_uid: str) -> None:
    pending = _menu_checks.pop(client_uid, None)
    entry = _running.pop(client_uid, None)
    if entry is not None:
        hooks.unregister(client_uid, entry[0])
    if pending is not None:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
    if entry is None:
        return
    service, task = entry
    try:
        await service.stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪看] 停下陪看时出错：{}", type(exc).__name__)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


MENU_SET = "watch-together-set"


async def _send_menu_reply(websocket, reply: dict) -> None:
    try:
        await websocket.send_text(json.dumps(reply, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪看] 右键“陪看”的回复没发出去：{}", type(exc).__name__)


def _menu_state(state_file) -> dict:
    return {
        "type": "watch-together-state",
        "enabled": state_file is not None,
        "watching": state_file is not None and read_watching(state_file),
    }


def _finish_check(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()  # A cancelled menu no longer awaits the provider task.


async def _check_and_enable(websocket, client_uid, service, modern, deadline) -> None:
    loop = asyncio.get_running_loop()
    check = asyncio.create_task(service.check_connection())
    check.add_done_callback(_finish_check)
    try:
        remaining = max(0.0, deadline - loop.time())
        done, _ = await asyncio.wait({check}, timeout=remaining)
        status = check.result() if done and loop.time() < deadline else "timeout"
        if hooks.get(client_uid) is not service:
            return
        if status == "ok":
            write_watching(service.state_file, True, datetime.now().astimezone())
            if not read_watching(service.state_file):
                raise OSError("choice_unconfirmed")
            await _send_menu_reply(websocket, _menu_state(service.state_file))
            return
        if not modern:
            # The old menu is waiting for this reply, independent of its toast.
            await _send_menu_reply(websocket, {"type": "watch-together-error"})
        await _send_menu_reply(websocket, watch_notice(
            "start", status, modern=modern, language=getattr(service, "language", "zh"),
        ))
    except Exception as exc:  # noqa: BLE001
        logger.info("[陪看] 右键“陪看”这次没办成：{}", type(exc).__name__)
        await _send_menu_reply(websocket, {"type": "watch-together-error"})
    finally:
        if not check.done():
            check.cancel()
        if _menu_checks.get(client_uid) is asyncio.current_task():
            _menu_checks.pop(client_uid, None)


async def menu_message(websocket, client_uid: str, context, message: dict) -> None:
    """Answer menu reads immediately and run a new tick's probe separately."""

    from ..settings_api import local_refusal_reason

    try:
        system = getattr(context, "system_config", None)
        if (
            getattr(system, "enable_proxy", False)
            or local_refusal_reason(websocket) is not None
        ):
            raise PermissionError("not_local")
        service = hooks.get(client_uid)
        state_file = getattr(service, "state_file", None)
        modern = message.get("notice_v2") is True
        if service is not None and modern:
            service.supports_watch_notice = True
        pending = _menu_checks.get(client_uid)
        if message.get("type") != MENU_SET:
            reply = _menu_state(state_file)
        else:
            watching = message.get("watching")
            if state_file is None or not isinstance(watching, bool):
                raise ValueError("invalid_value")
            if watching and not read_watching(state_file):
                if pending is None:
                    timeout = CHECK_TIMEOUT_SECONDS if modern else LEGACY_MENU_CHECK_SECONDS
                    deadline = asyncio.get_running_loop().time() + timeout
                    _menu_checks[client_uid] = asyncio.create_task(
                        _check_and_enable(websocket, client_uid, service, modern, deadline)
                    )
                return
            if pending is not None and not watching:
                pending.cancel()
                _menu_checks.pop(client_uid, None)
            write_watching(state_file, watching, datetime.now().astimezone())
            reply = _menu_state(state_file)
            if reply["watching"] is not watching:
                raise OSError("choice_unconfirmed")
    except Exception as exc:  # noqa: BLE001
        logger.info("[陪看] 右键“陪看”这次没办成：{}", type(exc).__name__)
        reply = {"type": "watch-together-error"}
    listener = hooks.listening_service(client_uid)
    if listener is not None and reply["type"] == "watch-together-state":
        reply["listening"] = listener.ticked()  # “陪听” sits beside “陪看” (MON-337).
    await _send_menu_reply(websocket, reply)


__all__ = [
    "build_service",
    "menu_message",
    "perceiver_factory",
    "speech_parts",
    "start_for_connection",
    "stop_for_connection",
    "summarizer",
]
