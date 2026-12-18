"""Starts and stops the watch-together service for a desktop connection (MON-98).

Only desktop pet connections get it (QQ and the other text channels never
do), and only one connection at a time: two would talk over the same film.
A failure here only logs a line; the connection itself always goes on.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

from loguru import logger

from ..data_paths import character_history_root, cache_root
from . import hooks
from .settings import WatchSettings
from .state import read_watching, watch_root, write_watching

# The 45-second picture copies live in the backend's cache folder, which is
# emptied whenever the backend exits; each copy is deleted after use anyway.
PROXY_DIR_NAME = "watch_together_proxy"
SUMMARY_MAX_OUTPUT_TOKENS = 2048

_running: dict[str, tuple[Any, asyncio.Task]] = {}


def summarizer(gemini, model: str, ledger, *, language: object = "zh"):
    """The text-only request that condenses what was watched (decision 22)."""

    from .perception import GeminiError
    from .prompts import summary_prompt
    from .usage import gemini_rmb, gemini_usage_tokens, gemini_worst_rmb

    async def summarize(summaries: list[str]) -> str | None:
        if not summaries or ledger.would_exceed(gemini_worst_rmb(model)):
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
                rmb, estimated = gemini_rmb(model, used_in, used_out), False
            elif exc.maybe_charged:
                rmb, estimated = gemini_worst_rmb(model), True
            else:
                rmb, estimated = 0.0, False
            ledger.record(
                kind="summary",
                model=model,
                route="relay_gemini",
                rmb=rmb,
                tokens=dict(prompt=used_in, output=used_out),
                seconds=time.perf_counter() - started,
                result=exc.code,
                estimated=estimated,
            )
            return None
        used_in, used_out = gemini_usage_tokens(reply.usage)
        if reply.usage:
            rmb, estimated = gemini_rmb(model, used_in, used_out), False
        else:
            rmb, estimated = gemini_worst_rmb(model), True
        ledger.record(
            kind="summary",
            model=model,
            route="relay_gemini",
            rmb=rmb,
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


def perceiver_factory(settings, *, gemini, cache, ledger, proxy_dir, project_root):
    """``make_perceiver`` with the settings; the rehearsal tool uses it too."""

    from .perception import Perceiver

    finder, extractor, speech_reason = speech_parts(project_root)

    def make_perceiver(video):
        return Perceiver(
            video,
            gemini=gemini,
            cache=cache,
            ledger=ledger,
            primary_model=settings.perception_model,
            fallback_model=settings.perception_fallback_model,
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
    from ..video_analysis import settings_from_character_config
    from .brain import ChatBackground, WatchBrain, make_relay_llm
    from .perception import GeminiClient, PerceptionCache
    from .potplayer import PotPlayerClient
    from .service import WatchService
    from .speaker import LineSpeaker
    from .usage import UsageLedger

    character = context.character_config
    language = getattr(character, "reply_language", "zh")
    # The same root a desktop chat turn uses (RINNE_DATA_ROOT when set).
    history_root = character_history_root(character.conf_uid)
    absolute_root = Path(history_root)
    if not absolute_root.is_absolute():
        absolute_root = project_root / absolute_root
    watch_dir = watch_root(absolute_root)
    ledger = UsageLedger(watch_dir / "usage.jsonl", settings.daily_cap_rmb)
    gemini = GeminiClient(settings_from_character_config(character))
    make_perceiver = perceiver_factory(
        settings,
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

    async def start_program_turn(text: str, kind: str):
        await handler._handle_conversation_trigger(
            websocket,
            client_uid,
            {"type": "watch-together-turn", "text": text, "kind": kind},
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
        watch_dir=watch_dir,
        player=PotPlayerClient(),
        make_perceiver=make_perceiver,
        brain=brain,
        speaker=speaker,
        send=websocket.send_text,
        wait_playback=wait_playback,
        conversation_tasks=handler.current_conversation_tasks,
        start_program_turn=start_program_turn,
        store_chat=store_chat,
        summarize=summarizer(
            gemini, settings.perception_model, ledger, language=language
        ),
        ledger=ledger,
        language=language,
    )


async def start_for_connection(
    handler, websocket, client_uid: str, context, *, project_root: Path | None = None
):
    """The running service, or None when the mode is off or cannot start."""

    agent_config = getattr(context.character_config, "agent_config", None)
    settings = WatchSettings.from_config(getattr(agent_config, "watch_together", None))
    if settings.enabled is not True:
        return None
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
    hooks.register(client_uid, service)
    _running[client_uid] = (service, asyncio.create_task(service.run()))
    logger.info("[陪看] 陪看已就绪，等右键“陪看”打勾")
    return service


async def stop_for_connection(client_uid: str) -> None:
    entry = _running.pop(client_uid, None)
    if entry is None:
        return
    service, task = entry
    hooks.unregister(client_uid, service)
    try:
        await service.stop()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪看] 停下陪看时出错：{}", type(exc).__name__)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


MENU_SET = "watch-together-set"


async def menu_message(websocket, client_uid: str, context, message: dict) -> None:
    """The pet's right-click "陪看" item, over the pet's own socket.

    ``watch-together-read`` answers with the master switch and the tick;
    ``watch-together-set`` writes the tick first. Only a local desktop client
    may ask, by the same rule as the settings window. No chat and no model
    request: the running service notices a new tick within a second.
    """

    from ..settings_api import local_refusal_reason

    reply: dict = {"type": "watch-together-error"}
    try:
        system = getattr(context, "system_config", None)
        if (
            getattr(system, "enable_proxy", False)
            or local_refusal_reason(websocket) is not None
        ):
            raise PermissionError("not_local")
        # Only the connection that runs the service may tick it; with the
        # master switch off there is none, and the item shows greyed out.
        state_file = getattr(hooks.get(client_uid), "state_file", None)
        enabled = state_file is not None
        if message.get("type") == MENU_SET:
            watching = message.get("watching")
            if not enabled or not isinstance(watching, bool):
                raise ValueError("invalid_value")
            write_watching(state_file, watching, datetime.now().astimezone())
            if read_watching(state_file) is not watching:
                raise OSError("choice_unconfirmed")
        reply = {
            "type": "watch-together-state",
            "enabled": enabled,
            "watching": bool(enabled and read_watching(state_file)),
        }
    except Exception as exc:  # noqa: BLE001
        logger.info("[陪看] 右键“陪看”这次没办成：{}", type(exc).__name__)
    try:
        await websocket.send_text(json.dumps(reply))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪看] 右键“陪看”的回复没发出去：{}", type(exc).__name__)


__all__ = [
    "build_service",
    "menu_message",
    "perceiver_factory",
    "speech_parts",
    "start_for_connection",
    "stop_for_connection",
    "summarizer",
]
