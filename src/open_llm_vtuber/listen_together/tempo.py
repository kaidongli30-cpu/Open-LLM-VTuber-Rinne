"""The beat of a saved song, so that she sways in time with it."""

from __future__ import annotations

import numpy as np

from .align import RATE

_HOP = 40  # 10 ms at 4 kHz
SWAY_SECONDS = (1.9, 3.0)  # one slow sway, left and right


def beat(wave: np.ndarray) -> tuple[float, float] | None:
    """(seconds per beat, when one beat falls), or None without a clear beat."""

    usable = len(wave) // _HOP * _HOP
    if usable < 30 * RATE:
        return None
    level = np.sqrt((wave[:usable].reshape(-1, _HOP) ** 2).mean(axis=1))
    rise = np.maximum(0.0, np.diff(np.log(level + 1e-3), prepend=0.0))
    rise[0] = 0.0
    rise -= rise.mean()
    size = 2 ** int(np.ceil(np.log2(2 * len(rise))))
    spectrum = np.fft.rfft(rise, size)
    same = np.fft.irfft(np.abs(spectrum) ** 2, size)[:2000]
    if same[0] <= 0:
        return None
    # The comb of four multiples keeps a real beat from losing to its echoes.
    lags = np.arange(27, 70, 0.02)  # 86 to 222 beats a minute
    at = lambda lag: np.interp(lag, np.arange(len(same)), same)  # noqa: E731
    score = sum(at(lags * k) for k in (1, 2, 4, 8)) / 4 / same[0]
    best = int(score.argmax())
    if score[best] < 0.08:
        return None
    period = lags[best]
    # Over the whole song a tiny error adds up, so settle on the exact period.
    # The comb may have taken two beats for one, and those cancel out in this
    # sum. Half of what it found never does, so that is what gets measured.
    times, hits = np.arange(len(rise)), np.maximum(rise, 0)

    def pull(length: float) -> complex:
        return (hits * np.exp(-2j * np.pi * times / length)).sum()

    near = period / 2 * np.linspace(0.996, 1.004, 161)
    period = near[int(np.abs([pull(length) for length in near]).argmax())]
    if abs(pull(period * 2)) > 0.4 * abs(pull(period)):
        period *= 2
    phase = -np.angle(pull(period)) / (2 * np.pi)
    return float(period * _HOP / RATE), float((phase % 1.0) * period * _HOP / RATE)


def sway(found: tuple[float, float] | None, place: float) -> tuple[float, float] | None:
    """(length of one sway, seconds until the next beat) for this moment."""

    if found is None:
        return None
    period, first = found
    whole = period
    while whole < SWAY_SECONDS[0]:
        whole *= 2
    if whole > SWAY_SECONDS[1]:
        whole = whole / 2 * 1.5 if whole / 2 * 1.5 >= SWAY_SECONDS[0] else whole / 2
    return whole, (first - place) % period
