import asyncio
import re
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Optional, Union, Any, List, Dict
import numpy as np
import json
from loguru import logger

from ..message_handler import message_handler
from ..prompt_locale import localized_text
from ..ui_messages import ui_error_message
from .types import BroadcastContext, ConversationOutputMode, WebSocketSend
from .tts_manager import DEFAULT_TTS_REFERENCE, TTSTaskManager
from ..agent.output_types import SentenceOutput, AudioOutput, DisplayText
from ..agent.input_types import BatchInput, TextData, ImageData, TextSource, ImageSource
from ..asr.asr_interface import ASRInterface
from ..live2d_model import (
    Live2dModel,
    normalize_known_emotion_tags,
    sanitize_preserving_qq_stickers,
)
from ..memory.child_event_activity import note_child_event_activity
from ..tts.tts_interface import TTSInterface
from ..utils.stream_audio import prepare_audio_payload
from ..utils.tts_preprocessor import strip_leading_ellipsis
from ..privacy_logging import text_log_fields


SPECIAL_TTS_REFERENCE_EMOTIONS = ("surprise", "flustered", "shy", "angry")

_TTS_EMOTION_EXPRESSION_ALIASES = {
    "surprise": ("surprise", "surprised"),
    "surprised": ("surprised", "surprise"),
}


def _extract_configured_reference_emotions(
    tts_engine: Optional[Any],
) -> Optional[tuple[str, ...]]:
    """Return normalized configured emotion keys from a TTS engine.

    Returns ``None`` when ``tts_engine`` has no mapping ``emotion_references``
    attribute (preserving the legacy four-emotion fallback for non-GPT-SoVITS
    engines and test stubs), or ``()`` when ``emotion_references`` is explicitly
    an empty mapping (e.g. spirit form with ``use_for_all_emotions: true``).
    """
    raw_references = getattr(tts_engine, "emotion_references", None)
    if not isinstance(raw_references, Mapping):
        return None
    if not raw_references:
        return ()
    keys: list[str] = []
    seen: set[str] = set()
    for key, value in raw_references.items():
        if value is None:
            continue
        normalized = str(key).strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            keys.append(normalized)
    return tuple(keys)


def _normalize_candidate_emotions(
    configured_emotions: Optional[Iterable[str]],
) -> tuple[str, ...]:
    if configured_emotions is None:
        return SPECIAL_TTS_REFERENCE_EMOTIONS

    source = (
        configured_emotions.keys()
        if isinstance(configured_emotions, Mapping)
        else configured_emotions
    )
    candidates: list[str] = []
    seen: set[str] = set()
    for emotion in source:
        normalized = str(emotion).strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            candidates.append(normalized)

    # Both "surprise" and "surprised" map to expression 7; prefer "surprise"
    # whenever both are configured so routing does not depend on key order.
    if "surprise" in seen and "surprised" in seen:
        surprise_idx = candidates.index("surprise")
        surprised_idx = candidates.index("surprised")
        if surprised_idx < surprise_idx:
            candidates.pop(surprise_idx)
            candidates.insert(surprised_idx, "surprise")

    return tuple(candidates)


def _select_tts_reference_emotion(
    actions: Optional[Any],
    live2d_model: Live2dModel,
    configured_emotions: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """Return the first configured special emotion represented by Live2D actions."""
    if not actions or not actions.expressions:
        return None

    candidates = _normalize_candidate_emotions(configured_emotions)
    raw_emo_map = getattr(live2d_model, "emo_map", None) or {}
    emo_map = {str(key).strip().lower(): value for key, value in raw_emo_map.items()}

    for expression in actions.expressions:
        expression_str = str(expression)
        for emotion in candidates:
            lookup_keys = _TTS_EMOTION_EXPRESSION_ALIASES.get(emotion, (emotion,))
            for lookup_key in lookup_keys:
                mapped_expression = emo_map.get(lookup_key)
                if (
                    mapped_expression is not None
                    and str(mapped_expression) == expression_str
                ):
                    return emotion

    # A recognized non-special expression explicitly restores the default reference.
    return DEFAULT_TTS_REFERENCE


# Convert class methods to standalone functions
def create_batch_input(
    input_text: str,
    images: Optional[List[Dict[str, Any]]],
    from_name: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> BatchInput:
    """Create batch input for agent processing"""
    return BatchInput(
        texts=[
            TextData(source=TextSource.INPUT, content=input_text, from_name=from_name)
        ],
        images=[
            ImageData(
                source=ImageSource(img["source"]),
                data=img["data"],
                mime_type=img["mime_type"],
                persist=bool(img.get("persist", False)),
            )
            for img in (images or [])
        ]
        if images
        else None,
        metadata=metadata,
    )


async def _translate_text_if_needed(
    text: str,
    translate_engine: Optional[Any],
) -> str:
    """Translate non-empty text in a worker thread when translation is enabled."""
    if not translate_engine:
        return text

    text = strip_leading_ellipsis(text)
    if not len(re.sub(r"[\s.,!?，。！？、…\"“”'\(\)\[\]]+", "", text)):
        return text

    try:
        translated = await asyncio.to_thread(translate_engine.translate, text)
        if not translated or not translated.strip():
            raise ValueError("translation returned empty output")
        return translated
    except Exception as e:
        logger.warning(
            "Translation failed; keeping display text but suppressing TTS for this chunk: "
            f"{e}"
        )
        return ""


async def process_agent_output(
    output: Union[AudioOutput, SentenceOutput],
    character_config: Any,
    live2d_model: Live2dModel,
    tts_engine: TTSInterface,
    websocket_send: WebSocketSend,
    tts_manager: TTSTaskManager,
    translate_engine: Optional[Any] = None,
    output_mode: ConversationOutputMode = ConversationOutputMode.DESKTOP,
    *,
    follows_text: bool = False,
) -> str:
    """Process agent output with character information and optional translation"""
    output.display_text.name = character_config.character_name
    output.display_text.avatar = character_config.avatar

    full_response = ""
    try:
        if isinstance(output, SentenceOutput):
            full_response = await handle_sentence_output(
                output,
                live2d_model,
                tts_engine,
                websocket_send,
                tts_manager,
                translate_engine,
                output_mode,
                space_sentences=(
                    output_mode is ConversationOutputMode.DESKTOP
                    and getattr(character_config, "reply_language", "zh") == "en"
                ),
                follows_text=follows_text,
            )
        elif isinstance(output, AudioOutput):
            full_response = await handle_audio_output(
                output,
                websocket_send,
                output_mode,
            )
        else:
            logger.warning(f"Unknown output type: {type(output)}")
    except Exception as e:
        logger.error(f"Error processing agent output: {e}")
        message = ui_error_message(
            getattr(character_config, "reply_language", None), "response", f"Error processing response: {e}"
        )
        await websocket_send(json.dumps({"type": "error", "message": message}))

    return full_response


async def handle_sentence_output(
    output: SentenceOutput,
    live2d_model: Live2dModel,
    tts_engine: TTSInterface,
    websocket_send: WebSocketSend,
    tts_manager: TTSTaskManager,
    translate_engine: Optional[Any] = None,
    output_mode: ConversationOutputMode = ConversationOutputMode.DESKTOP,
    *,
    space_sentences: bool = False,
    follows_text: bool = False,
) -> str:
    """Handle sentence output type with optional translation support"""
    full_response = ""
    async for display_text, tts_text, actions in output:
        normalizer = getattr(live2d_model, "normalize_known_emotion_tags", None)
        emo_map = getattr(live2d_model, "emo_map", None)
        if isinstance(display_text.text, str):
            norm_display = (
                normalizer(display_text.text)
                if callable(normalizer)
                else normalize_known_emotion_tags(display_text.text, emo_map)
            )
            if norm_display != display_text.text:
                display_text = DisplayText(
                    text=norm_display,
                    name=display_text.name,
                    avatar=display_text.avatar,
                )
        if isinstance(tts_text, str):
            tts_text = (
                normalizer(tts_text)
                if callable(normalizer)
                else normalize_known_emotion_tags(tts_text, emo_map)
            )
        sanitize = getattr(live2d_model, "remove_unknown_emotion_tags", None)
        if callable(sanitize):
            # A QQ text turn (TEXT_ONLY) carries her sticker as a "[表情包:名字]" line; the private bridge turns that
            # into a real sticker, so it has to get past this clean-up.  Every other output still strips it.
            if output_mode is ConversationOutputMode.TEXT_ONLY and isinstance(display_text.text, str):
                shown = sanitize_preserving_qq_stickers(display_text.text, sanitize)
            else:
                shown = sanitize(display_text.text)
            display_text = DisplayText(
                text=shown,
                name=display_text.name,
                avatar=display_text.avatar,
            )
            tts_text = sanitize(tts_text) if isinstance(tts_text, str) else tts_text
        logger.debug("Processing output: {}", text_log_fields(tts_text))

        if space_sentences:
            # The renderer and history writer both concatenate this display text.
            # Prefix continuations so neither the start nor end needs trimming.
            shown = display_text.text.strip()
            if shown and (follows_text or full_response):
                shown = " " + shown
            display_text = replace(display_text, text=shown)

        full_response += display_text.text
        if output_mode is ConversationOutputMode.TEXT_ONLY:
            await websocket_send(
                json.dumps(
                    {"type": "full-text", "text": display_text.text},
                    ensure_ascii=False,
                )
            )
            continue

        configured_emotions = _extract_configured_reference_emotions(tts_engine)
        reference_emotion = _select_tts_reference_emotion(
            actions,
            live2d_model,
            configured_emotions=configured_emotions,
        )
        resolved_reference_emotion = tts_manager.resolve_reference_emotion(
            reference_emotion
        )

        # SentenceDivider has already produced one semantic sentence.  Keep its
        # display text, filtered speech, action and reference emotion together;
        # independently splitting display/TTS text creates orphan subtitle or
        # audio chunks whenever tags and parenthesized actions are removed.
        translated_tts_text = await _translate_text_if_needed(
            tts_text, translate_engine
        )

        if translate_engine and tts_text:
            logger.info(
                f"Sentence translated: '''{tts_text}''' -> '''{translated_tts_text}'''"
            )

        if not display_text.text and not translated_tts_text:
            continue

        await tts_manager.speak(
            tts_text=translated_tts_text,
            display_text=display_text,
            actions=actions,
            live2d_model=live2d_model,
            tts_engine=tts_engine,
            websocket_send=websocket_send,
            reference_emotion=resolved_reference_emotion,
        )
    return full_response


async def handle_audio_output(
    output: AudioOutput,
    websocket_send: WebSocketSend,
    output_mode: ConversationOutputMode = ConversationOutputMode.DESKTOP,
) -> str:
    """Process and send AudioOutput directly to the client"""
    full_response = ""
    async for audio_path, display_text, transcript, actions in output:
        full_response += transcript
        if output_mode is ConversationOutputMode.TEXT_ONLY:
            await websocket_send(
                json.dumps(
                    {"type": "full-text", "text": transcript},
                    ensure_ascii=False,
                )
            )
            continue
        audio_payload = prepare_audio_payload(
            audio_path=audio_path,
            display_text=display_text,
            actions=actions.to_dict() if actions else None,
        )
        await websocket_send(json.dumps(audio_payload))
    return full_response


async def send_conversation_start_signals(websocket_send: WebSocketSend, *, language: object = "zh") -> None:
    """Send initial conversation signals"""
    await websocket_send(
        json.dumps(
            {
                "type": "control",
                "text": "conversation-chain-start",
            }
        )
    )
    text = localized_text(language, "Thinking...", "Thinking...", "考えています……")
    await websocket_send(json.dumps({"type": "full-text", "text": text}))


async def process_user_input(
    user_input: Union[str, np.ndarray],
    asr_engine: ASRInterface,
    websocket_send: WebSocketSend,
    attachments: Optional[List[Dict[str, Any]]] = None,
    *,
    conf_uid: str = "",
) -> str:
    """Process user input, converting audio to text if needed"""
    if isinstance(user_input, np.ndarray):
        logger.info("Transcribing audio input...")
        input_text = await asr_engine.async_transcribe_np(user_input)
        note_child_event_activity(conf_uid, input_text)
        transcription = {"type": "user-input-transcription", "text": input_text}
        if attachments:
            transcription["attachments"] = attachments
        await websocket_send(json.dumps(transcription))
        return input_text
    return user_input


async def finalize_conversation_turn(
    tts_manager: TTSTaskManager,
    websocket_send: WebSocketSend,
    client_uid: str,
    broadcast_ctx: Optional[BroadcastContext] = None,
) -> None:
    """Finalize a conversation turn"""
    if tts_manager.task_list:
        await asyncio.gather(*tts_manager.task_list)

    # Silent actions and translation failures still carry display text and
    # expressions. They have no synthesis task, but must survive cleanup and
    # finish in the frontend before the next conversation turn is announced.
    if tts_manager.has_output or tts_manager.task_list:
        await tts_manager.wait_until_payloads_sent()
        await websocket_send(json.dumps({"type": "backend-synth-complete"}))

        response = await message_handler.wait_for_response(
            client_uid, "frontend-playback-complete"
        )

        if not response:
            logger.warning(f"No playback completion response from {client_uid}")
            return

    await websocket_send(json.dumps({"type": "force-new-message"}))

    if broadcast_ctx and broadcast_ctx.broadcast_func:
        await broadcast_ctx.broadcast_func(
            broadcast_ctx.group_members,
            {"type": "force-new-message"},
            broadcast_ctx.current_client_uid,
        )

    await send_conversation_end_signal(websocket_send, broadcast_ctx)


async def send_conversation_end_signal(
    websocket_send: WebSocketSend,
    broadcast_ctx: Optional[BroadcastContext],
    session_emoji: str = "😊",
) -> None:
    """Send conversation chain end signal"""
    chain_end_msg = {
        "type": "control",
        "text": "conversation-chain-end",
    }

    await websocket_send(json.dumps(chain_end_msg))

    if broadcast_ctx and broadcast_ctx.broadcast_func and broadcast_ctx.group_members:
        await broadcast_ctx.broadcast_func(
            broadcast_ctx.group_members,
            chain_end_msg,
        )

    logger.info(f"😎👍✅ Conversation Chain {session_emoji} completed!")


def cleanup_conversation(tts_manager: TTSTaskManager, session_emoji: str) -> None:
    """Clean up conversation resources"""
    tts_manager.clear()
    logger.debug(f"🧹 Clearing up conversation {session_emoji}.")


EMOJI_LIST = [
    "🐶",
    "🐱",
    "🐭",
    "🐹",
    "🐰",
    "🦊",
    "🐻",
    "🐼",
    "🐨",
    "🐯",
    "🦁",
    "🐮",
    "🐷",
    "🐸",
    "🐵",
    "🐔",
    "🐧",
    "🐦",
    "🐤",
    "🐣",
    "🐥",
    "🦆",
    "🦅",
    "🦉",
    "🦇",
    "🐺",
    "🐗",
    "🐴",
    "🦄",
    "🐝",
    "🌵",
    "🎄",
    "🌲",
    "🌳",
    "🌴",
    "🌱",
    "🌿",
    "☘️",
    "🍀",
    "🍂",
    "🍁",
    "🍄",
    "🌾",
    "💐",
    "🌹",
    "🌸",
    "🌛",
    "🌍",
    "⭐️",
    "🔥",
    "🌈",
    "🌩",
    "⛄️",
    "🎃",
    "🎄",
    "🎉",
    "🎏",
    "🎗",
    "🀄️",
    "🎭",
    "🎨",
    "🧵",
    "🪡",
    "🧶",
    "🥽",
    "🥼",
    "🦺",
    "👔",
    "👕",
    "👜",
    "👑",
]
