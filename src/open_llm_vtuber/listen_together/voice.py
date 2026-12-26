"""Rinne's lines a little louder: music is mastered far louder than speech."""

from __future__ import annotations

import base64
import io
import wave

from loguru import logger
import numpy as np

GAIN = 10 ** (6 / 20)
_KNEE = 0.7  # above this the peaks are rounded off instead of clipped


def louder(payload: dict, gain: float = GAIN) -> dict:
    """The same line, louder; the mouth uses ``volumes`` and is unchanged."""

    try:
        with wave.open(io.BytesIO(base64.b64decode(payload["audio"]))) as source:
            if source.getsampwidth() != 2:
                return payload
            settings = source.getparams()
            sound = np.frombuffer(source.readframes(source.getnframes()), "<i2")
        level = sound.astype(np.float32) / 32768 * gain
        size = np.abs(level)
        room = 0.99 - _KNEE
        soft = np.sign(level) * (_KNEE + room * np.tanh((size - _KNEE) / room))
        out = np.where(size > _KNEE, soft, level)
        target = io.BytesIO()
        with wave.open(target, "wb") as result:
            result.setparams(settings)
            result.writeframes((out * 32767).astype("<i2").tobytes())
    except Exception as exc:  # noqa: BLE001
        logger.debug("[陪听] 声音没能调大：{}", type(exc).__name__)
        return payload
    return {**payload, "audio": base64.b64encode(target.getvalue()).decode("ascii")}
