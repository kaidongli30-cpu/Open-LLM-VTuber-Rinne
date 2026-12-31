"""Turning one watch line into a ready audio message, and sending it (MON-98).

A line is prepared minutes before it is said: the same text handling as a
normal reply (emotion tags, actions in brackets, the TTS filter), translated
to Japanese, synthesized with the reference voice chosen by its expression,
then kept in memory as a ready ``audio`` message. The audio file is deleted
right away. Saying it later is one normal chain, so the pet accepts an
interrupt while she talks.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable

from loguru import logger

from ..agent.output_types import Actions, DisplayText
from ..config_manager import TTSPreprocessorConfig
from ..conversations.conversation_utils import (
    _extract_configured_reference_emotions,
    _select_tts_reference_emotion,
    _translate_text_if_needed,
)
from ..conversations.tts_manager import DEFAULT_TTS_REFERENCE
from ..live2d_model import normalize_known_emotion_tags
from ..utils.stream_audio import prepare_audio_payload
from ..utils.tts_preprocessor import tts_filter as filter_text

PARENTHESES = re.compile(r"（[^（）]*）|\([^()]*\)")


@dataclass
class PreparedLine:
    payload: dict
    duration: float
    display: str
    expression: str


def payload_duration(payload: dict) -> float:
    volumes = payload.get("volumes") or []
    return len(volumes) * float(payload.get("slice_length") or 20) / 1000.0


class LineSpeaker:
    def __init__(
        self,
        *,
        live2d_model,
        tts_engine,
        translate_engine=None,
        tts_preprocessor_config: TTSPreprocessorConfig | None = None,
        character_name: str = "",
        avatar: str = "",
    ) -> None:
        self.live2d_model = live2d_model
        self.tts_engine = tts_engine
        self.translate_engine = translate_engine
        # The character's own filter settings; the field defaults when absent
        # (the translator settings are not used here).
        self.config = tts_preprocessor_config or TTSPreprocessorConfig.model_construct(
            remove_special_char=True
        )
        self.character_name = character_name
        self.avatar = avatar

    def expression_index(self, label: str):
        return (getattr(self.live2d_model, "emo_map", None) or {}).get(label)

    def texts(self, line: str) -> tuple[str, str]:
        """(display text, text for TTS), handled like a normal reply."""

        emo_map = getattr(self.live2d_model, "emo_map", None) or {}
        normalizer = getattr(self.live2d_model, "normalize_known_emotion_tags", None)
        display = (
            normalizer(line)
            if callable(normalizer)
            else normalize_known_emotion_tags(line, emo_map)
        )
        sanitize = getattr(self.live2d_model, "remove_unknown_emotion_tags", None)
        if callable(sanitize):
            display = sanitize(display)
        for key in emo_map.keys():
            display = re.sub(rf"\[{re.escape(str(key))}\]", "", display, flags=re.IGNORECASE)
        display = display.strip()
        spoken = PARENTHESES.sub("", display).strip()
        spoken = filter_text(
            text=spoken,
            remove_special_char=self.config.remove_special_char,
            ignore_brackets=self.config.ignore_brackets,
            ignore_parentheses=self.config.ignore_parentheses,
            ignore_asterisks=self.config.ignore_asterisks,
            ignore_angle_brackets=self.config.ignore_angle_brackets,
        )
        return display, spoken

    def actions_for(self, expression: str) -> Actions | None:
        index = self.expression_index(expression)
        return Actions(expressions=[index]) if index is not None else None

    async def prepare(self, line: str, expression: str) -> PreparedLine | None:
        display, spoken = self.texts(line)
        if not display:
            return None
        actions = self.actions_for(expression)
        configured_emotions = _extract_configured_reference_emotions(self.tts_engine)
        reference = _select_tts_reference_emotion(
            actions,
            self.live2d_model,
            configured_emotions=configured_emotions,
        )
        if reference == DEFAULT_TTS_REFERENCE:
            reference = None
        translated = await _translate_text_if_needed(spoken, self.translate_engine)
        audio_path = None
        try:
            if translated:
                audio_path = await self._generate(translated, reference)
            payload = prepare_audio_payload(
                audio_path=audio_path,
                display_text=DisplayText(
                    text=display, name=self.character_name, avatar=self.avatar
                ),
                actions=actions,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[陪看] 这句语音没合成出来：{}", type(exc).__name__)
            return None
        finally:
            if audio_path:
                try:
                    self.tts_engine.remove_file(audio_path)
                except Exception:  # noqa: BLE001
                    pass
        return PreparedLine(
            payload=payload,
            duration=payload_duration(payload),
            display=display,
            expression=expression,
        )

    async def _generate(self, text: str, reference: str | None) -> str:
        name = (
            f"watch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        emotional = getattr(self.tts_engine, "async_generate_audio_with_emotion", None)
        if reference and callable(emotional):
            return await emotional(text=text, emotion=reference, file_name_no_ext=name)
        return await self.tts_engine.async_generate_audio(
            text=text, file_name_no_ext=name
        )

    def expression_payload(self, expression: str) -> dict | None:
        actions = self.actions_for(expression)
        if actions is None:
            return None
        return prepare_audio_payload(None, display_text=None, actions=actions)


async def send_line(
    send: Callable[[str], Awaitable[Any]],
    prepared: PreparedLine,
    wait_playback: Callable[[float], Awaitable[dict | None]],
    *,
    extra_timeout: float,
    on_audio_sent: Callable[[], Any] | None = None,
    on_playback_done: Callable[[], Awaitable[Any]] | None = None,
) -> bool:
    """One chain like a normal turn, without "Thinking...".

    Returns False when the pet never reported the end of playback.
    """

    await send(json.dumps({"type": "control", "text": "conversation-chain-start"}))
    await send(json.dumps(prepared.payload))
    if on_audio_sent is not None:
        on_audio_sent()
    await send(json.dumps({"type": "backend-synth-complete"}))
    response = await wait_playback(prepared.duration + extra_timeout)
    if on_playback_done is not None:
        await on_playback_done()
    await send(json.dumps({"type": "force-new-message"}))
    await send(json.dumps({"type": "control", "text": "conversation-chain-end"}))
    if response is None:
        logger.warning("[陪看] 桌宠没回放完的消息，按超时收尾")
    return response is not None
