"""Where a song really changes (MON-337).

Gemini tells the parts of a song apart well, but its times are often some
seconds off: a drop at 3:12 was noted as 3:22, and Rinne said “suddenly” ten
seconds late. So each noted time is moved to the change in the recording that
it most likely means.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import re
import subprocess

from loguru import logger
import numpy as np

from .prompts import Notes, clock, parse_clock

RATE = 32_000  # a drop is often heard in the highest sounds
_STEP = 0.25  # seconds per look
_FRAME = 1024
_SIDE = 4.0  # seconds compared before and after a moment
_BANDS = (30, 100, 300, 1000, 3000, 8000, 15000)
_DEEP = 30.0  # dB below the loudest: quieter than this is all the same
REACH = 13.0  # a note may be this far off
CLEAR = 0.45  # of the song's big changes


def changes(wave: np.ndarray) -> list[tuple[float, float]]:
    """(second, strength) of the clear changes; the big ones are 1."""

    hop = int(_STEP * RATE) // _FRAME * _FRAME
    step, count = hop / RATE, len(wave) // hop
    if count < 8 * _SIDE / step:
        return []
    shape = np.hanning(_FRAME).astype(np.float32)
    pitch = np.fft.rfftfreq(_FRAME, 1 / RATE)
    bands = [(pitch >= low) & (pitch < high) for low, high in zip(_BANDS, _BANDS[1:])]
    look = np.zeros((count, len(bands)), np.float32)
    for index in range(count):
        frames = wave[index * hop : (index + 1) * hop].reshape(-1, _FRAME)
        power = np.abs(np.fft.rfft(frames * shape, axis=1)) ** 2
        look[index] = [power[:, band].sum(axis=1).mean() for band in bands]
    look = 10 * np.log10(look + 1e-9)
    look = np.maximum(look, look.max(axis=0) - _DEEP)
    side = round(_SIDE / step)
    total = np.vstack([np.zeros(look.shape[1]), np.cumsum(look, axis=0)])
    places = np.arange(side, count - side + 1)
    before = (total[places] - total[places - side]) / side
    after = (total[places + side] - total[places]) / side
    turn = np.sqrt(((after - before) ** 2).sum(axis=1))
    if turn.max() <= 0:
        return []
    peak = [turn[max(0, i - side) : i + side + 1].max() == turn[i] for i in range(len(turn))]
    turn = np.minimum(1.0, turn / np.percentile(turn, 97))
    return [
        (float(places[i] * step), float(turn[i]))
        for i in range(len(turn))
        if peak[i] and turn[i] >= CLEAR
    ]


def settle(at: float, found: list[tuple[float, float]]) -> float:
    """The change this time means, or the time itself when none is near."""

    near = [(s / (1 + ((t - at) / 8) ** 2), t) for t, s in found if abs(t - at) <= REACH]
    return max(near)[1] if near else at


def on_time(notes: Notes, found: list[tuple[float, float]]) -> Notes:
    parts = []
    for part in notes.parts:
        at = part.at if part.at < 2 else settle(part.at, found)
        # Two notes must not land on the same moment or change places.
        if parts and at <= parts[-1].at:
            at = part.at
        if parts and at <= parts[-1].at:
            at = parts[-1].at + 1
        parts.append(replace(part, at=at))
    best = re.sub(
        r"\d{1,2}[:：]\d{2}",
        lambda match: clock(settle(parse_clock(match[0]) or 0.0, found)), notes.best,
    )
    return replace(notes, parts=tuple(parts), best=best)


def load(path: Path) -> np.ndarray:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE),
         "-f", "s16le", "-"],
        check=True, capture_output=True, timeout=120,
        creationflags=0x08000000 if os.name == "nt" else 0,  # no window
    )
    return np.frombuffer(result.stdout, "<i2").astype(np.float32) / 32768.0


def of_song(path: Path) -> list[tuple[float, float]]:
    try:
        return changes(load(path))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪听] 没法核对这首歌的时间：{}", type(exc).__name__)
        return []
