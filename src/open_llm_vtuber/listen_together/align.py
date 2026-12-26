"""Find where a few seconds of sound sit inside a longer recording."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATE = 4_000
# The same recording scored 0.51 or more and other songs 0.16 or less (12-22).
MATCH = 0.35
# Whole songs: 0.87 or more after another codec, volume or limiter; 0.84 or
# less once someone else's voice is mixed in at half the level (12-22).
SAME = 0.85


def to_mono(samples: np.ndarray, rate: int) -> np.ndarray:
    """int16 ``(n, channels)`` to float32 mono at ``RATE`` (rate divisible by it)."""

    step = rate // RATE
    mono = samples.astype(np.float32).mean(axis=1) / 32768.0
    usable = len(mono) // step * step
    return mono[:usable].reshape(-1, step).mean(axis=1)


def similarity(song: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """How alike ``clip`` and the song are, for every start in the song (0 to 1)."""

    if len(clip) == 0 or len(song) < len(clip):
        return np.zeros(0, np.float32)
    size = 1 << int(np.ceil(np.log2(len(song) + len(clip))))
    clip = clip - clip.mean()
    product = np.fft.rfft(song, size) * np.conj(np.fft.rfft(clip, size))
    cross = np.fft.irfft(product, size)[: len(song) - len(clip) + 1]
    energy = np.concatenate([[0.0], np.cumsum(song.astype(np.float64) ** 2)])
    local = np.sqrt(np.maximum(energy[len(clip):] - energy[: -len(clip)], 1e-3))
    return (np.abs(cross) / (local * np.linalg.norm(clip) + 1e-9)).astype(np.float32)


@dataclass(frozen=True)
class Found:
    seconds: float
    score: float


def locate(song: np.ndarray, clip: np.ndarray) -> Found | None:
    """Where ``clip`` starts in ``song``, or None when it is not this song."""

    scores = similarity(song, clip)
    if len(scores) == 0 or np.sqrt((clip**2).mean()) < 1e-3:
        return None
    best = int(scores.argmax())
    if scores[best] < MATCH:
        return None
    return Found(best / RATE, float(scores[best]))


def same_recording(new: np.ndarray, old: np.ndarray) -> bool:
    """Whether two whole songs are one recording under two names.

    Eight pieces must sit at the same distance and be nearly identical, so a
    MAD built on the same backing track stays a song of its own. The bass is
    turned down first: every site shifts it a little.
    """

    new, old = np.diff(new), np.diff(old)
    piece = 5 * RATE
    if min(len(new), len(old)) < 2 * piece:
        return False
    scores, shifts = [], []
    for part in (0.5, 0.25, 0.75, 0.1, 0.35, 0.6, 0.85, 0.15):
        start = int(part * (len(new) - piece))
        found = similarity(old, new[start : start + piece])
        best = int(found.argmax())
        scores.append(float(found[best]))
        shifts.append((best - start) / RATE)
        if len(scores) == 3 and max(scores) < 0.4:
            return False
    together = np.abs(np.asarray(shifts) - np.median(shifts)) < 0.1
    return bool(together.sum() >= 6 and np.median(scores) >= SAME)


def restarts(song: np.ndarray, minimum: float = 45.0) -> list[float]:
    """Seconds where the same recording begins again (single-song repeat).

    Electronic music repeats loops exactly, so one match is not enough: three
    pieces of the opening must all come back at the same distance.
    """

    piece, offsets = 6 * RATE, (0, 9 * RATE, 21 * RATE)
    if len(song) < int(minimum * RATE) + offsets[-1] + piece:
        return []
    total = None
    for offset in offsets:
        clip = song[offset : offset + piece]
        if np.sqrt((clip**2).mean()) < 1e-3:
            continue
        scores = similarity(song[offset:], clip)
        total = scores if total is None else np.minimum(total[: len(scores)], scores)
    if total is None:
        return []
    found, start = [], int(minimum * RATE)
    while start < len(total):
        hits = np.flatnonzero(total[start:] > 0.8)
        if len(hits) == 0:
            break
        first = start + int(hits[0])
        best = first + int(total[first : first + RATE].argmax())
        found.append(best / RATE)
        start = best + int(minimum * RATE)
    return found
