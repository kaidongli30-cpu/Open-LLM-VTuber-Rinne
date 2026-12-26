"""Cut one program's sound into songs.

Players tell Windows (or their window title) which song it is, some also
whether it plays, never the position. So a song's edges come from title changes
and quiet spots, and whether it was heard to the end from how it stops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import wave

import numpy as np

from . import align
from .loopback import CHANNELS, RATE

FRAME = RATE // 20  # levels are kept per 50 ms
QUIET = 26.0  # RMS of int16 samples, about -62 dB
MIN_SECONDS = 45.0
MAX_SECONDS = 720.0
SETTLE = 4.0  # the title can follow the sound by this much
LOOK_BACK = 6.0
END_SILENCE = 8.0
CLOSE_PAUSED = 600.0
# A program that never says whether it plays: a quieter stretch than this is
# part of the song, a longer one is a pause.
BY_EAR_HOLD = 1.5


@dataclass(frozen=True)
class Key:
    app: str
    title: str
    artist: str = ""


@dataclass
class Take:
    """Raw sound of one title; ``start`` says how sure its beginning is."""

    key: Key
    path: Path | None  # None: a song we already have, only its length was kept
    start: str  # "clean", "unsure" or "cut"
    seconds: float
    overlong: bool = False


@dataclass(frozen=True)
class Song:
    """The part of a take worth keeping."""

    begin: float
    end: float
    complete: bool

    @property
    def seconds(self) -> float:
        return self.end - self.begin


def levels(samples: np.ndarray) -> np.ndarray:
    usable = len(samples) // FRAME * FRAME
    if not usable:
        return np.zeros(0, np.float32)
    blocks = samples[:usable].astype(np.float32).reshape(-1, FRAME * samples.shape[1])
    return np.sqrt((blocks**2).mean(axis=1))


def analyse(samples: np.ndarray, start: str) -> Song | None:
    """Pick the whole song out of a take, or None when there is none."""

    level = levels(samples)
    loud = np.flatnonzero(level > QUIET)
    if len(loud) == 0:
        return None
    begin, end = loud[0] * FRAME / RATE, (loud[-1] + 1) * FRAME / RATE
    mono = align.to_mono(samples, RATE)
    inside = mono[int(begin * align.RATE) : int(end * align.RATE)]
    edges = [0.0, *align.restarts(inside), end - begin]
    typical = float(np.median(level[loud]))
    tail = level[max(0, loud[-1] - 11) : loud[-1] + 1]
    faded = float(tail.mean()) < 0.25 * typical
    best: Song | None = None
    for index, (left, right) in enumerate(zip(edges, edges[1:])):
        first, last = index == 0, index == len(edges) - 2
        if first and start == "cut":
            continue
        sure_start = not first or start == "clean"
        song = Song(begin + left, begin + right, sure_start and (not last or faded))
        song = _trimmed(song, level)
        if not MIN_SECONDS <= song.seconds <= MAX_SECONDS:
            continue
        if best is None or (song.complete, song.seconds) > (best.complete, best.seconds):
            best = song
    return best


def _trimmed(song: Song, level: np.ndarray) -> Song:
    left, right = int(song.begin * RATE / FRAME), int(song.end * RATE / FRAME)
    loud = np.flatnonzero(level[left:right] > QUIET)
    if len(loud) == 0:
        return Song(song.begin, song.begin, False)
    step = FRAME / RATE
    return Song(
        max(0.0, (left + loud[0]) * step - 0.1),
        min(len(level) * step, (left + loud[-1] + 1) * step + 0.3),
        song.complete,
    )


@dataclass
class _Open:
    key: Key
    path: Path | None
    start: str
    writer: wave.Wave_write | None
    # For a song we have: only its last seconds, in case the next one begins
    # before its title shows.
    recent: np.ndarray = field(
        default_factory=lambda: np.zeros((0, CHANNELS), np.int16)
    )
    frames: int = 0
    level: list[float] = field(default_factory=list)
    pending: np.ndarray = field(
        default_factory=lambda: np.zeros((0, CHANNELS), np.int16)
    )
    overlong: bool = False

    @property
    def seconds(self) -> float:
        return self.frames / RATE


class Cutter:
    """Feed it sound and titles; it returns finished takes.

    ``now`` is a monotonic clock in seconds. Sound arrives in small blocks.
    """

    def __init__(
        self,
        folder: Path,
        known: Callable[[Key], bool] = lambda key: False,
        by_ear: bool = False,  # it does not say whether it plays
    ) -> None:
        self.folder, self._known = Path(folder), known
        self._by_ear, self._heard_at = by_ear, None
        self._take: _Open | None = None
        self._key: Key | None = None
        self._playing = False
        self._start = "clean"
        self._last_key: Key | None = None
        self._first = True
        self._change: tuple[Key | None, int] | None = None
        self._idle_since: float | None = None
        self._count = 0

    @property
    def recording(self) -> Key | None:
        take = self._take
        if take is None or take.writer is None or not self._playing:
            return None
        return take.key

    @property
    def already_have(self) -> Key | None:
        take = self._take
        if take is None or take.writer is not None or not self._playing:
            return None
        return take.key

    def feed(self, now: float, key: Key | None, playing: bool, sound) -> list[Take]:
        done: list[Take] = []
        audible = bool(
            len(sound) and np.sqrt((sound.astype(np.float32) ** 2).mean()) > QUIET
        )
        if audible:
            self._heard_at = now
        if self._by_ear:
            # It plays while it can be heard. At the first look the title alone
            # counts, so a song that was there before us is taken as half over.
            playing = key is not None if self._first else (
                self._heard_at is not None and now - self._heard_at <= BY_EAR_HOLD
            )
        if self._first:
            # The program was here before us: its song may be half over.
            self._first = False
            if key is not None:
                self._key = self._last_key = key
                self._start = "cut" if playing else "unsure"
        elif key != self._key:
            self._title(key)
        self._playing = playing
        if audible:
            self._idle_since = None
        elif self._idle_since is None:
            self._idle_since = now
        if key is not None and (audible or (playing and self._take is not None)):
            self._write(sound)
        if self._change is not None:
            _, at = self._change
            take = self._take
            settled = take is None or take.frames - at >= SETTLE * RATE
            if settled or self._idle(now) >= SETTLE:
                done += self._split()
        elif self._take is not None:
            idle = self._idle(now)
            if idle >= CLOSE_PAUSED or (idle >= END_SILENCE and self._looks_finished()):
                done += self._close("unsure")
        return done

    def finish(self) -> list[Take]:
        """The program closed or recording was paused."""

        done = self._split() if self._change is not None else []
        done += self._close("unsure")
        self._key, self._last_key, self._playing = None, None, False
        self._idle_since, self._first = None, True
        return done

    def discard(self) -> None:
        for take in self.finish():
            if take.path is not None:
                take.path.unlink(missing_ok=True)

    def _idle(self, now: float) -> float:
        return 0.0 if self._idle_since is None else now - self._idle_since

    def _title(self, key: Key | None) -> None:
        self._key = key
        if self._take is not None:
            # When it moves twice within a few seconds, keep the first spot.
            at = self._take.frames if self._change is None else self._change[1]
            self._change = (key, at)
        elif key is not None and key != self._last_key:
            self._start = "clean"
        if key is not None:
            self._last_key = key

    def _write(self, sound: np.ndarray) -> None:
        if self._take is None:
            self._open(self._start)
        take = self._take
        if take.seconds >= MAX_SECONDS + 60:
            take.overlong = True
            return
        if take.writer is None:
            keep = int((LOOK_BACK + 2 * SETTLE) * RATE)
            take.recent = np.concatenate([take.recent, sound])[-keep:]
        else:
            take.writer.writeframes(np.ascontiguousarray(sound).tobytes())
        take.frames += len(sound)
        joined = np.concatenate([take.pending, sound]) if len(take.pending) else sound
        usable = len(joined) // FRAME * FRAME
        take.level.extend(levels(joined[:usable]).tolist())
        take.pending = joined[usable:].copy()

    def _open(self, start: str) -> None:
        if self._known(self._key):
            self._take = _Open(self._key, None, start, None)
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self._count += 1
        path = self.folder / f"take-{id(self):x}-{self._count}.wav"
        writer = wave.open(str(path), "wb")
        writer.setnchannels(CHANNELS)
        writer.setsampwidth(2)
        writer.setframerate(RATE)
        self._take = _Open(self._key, path, start, writer)

    def _looks_finished(self) -> bool:
        level = np.asarray(self._take.level, np.float32)
        loud = np.flatnonzero(level > QUIET)
        if len(loud) == 0:
            return True
        tail = level[max(0, loud[-1] - 11) : loud[-1] + 1]
        return float(tail.mean()) < 0.25 * float(np.median(level[loud]))

    def _close(self, next_start: str) -> list[Take]:
        take, self._take = self._take, None
        self._start = next_start
        if take is None:
            return []
        if take.writer is not None:
            take.writer.close()
        if take.seconds < MIN_SECONDS:
            if take.path is not None:
                take.path.unlink(missing_ok=True)
            return []
        return [Take(take.key, take.path, take.start, take.seconds, take.overlong)]

    def _split(self) -> list[Take]:
        """End the old song at the quiet spot nearest the title change."""

        (key, at), self._change = self._change, None
        take = self._take
        if take is None:
            self._start = "clean"
            return []
        if key == take.key:
            return []  # It flickered and came back.
        level = np.asarray(take.level, np.float32)
        left = max(0, int((at - LOOK_BACK * RATE) / FRAME))
        right = min(len(level), int((at + SETTLE * RATE) / FRAME))
        run = _longest_quiet(level[left:right])
        if run is None:
            cut_old = cut_new = min(at, take.frames)
            start = "unsure"
        else:
            cut_old, cut_new = (left + run[0]) * FRAME, (left + run[1]) * FRAME
            start = "clean"
        self._take, self._start = None, start
        if take.writer is None:
            skip = max(0, cut_new - (take.frames - len(take.recent)))
            rest, done = take.recent[skip:], []
            if cut_old / RATE >= MIN_SECONDS:
                done.append(Take(take.key, None, take.start, cut_old / RATE))
            self._go_on(key, rest)
            return done
        take.writer.close()
        with wave.open(str(take.path), "rb") as source:
            source.setpos(min(cut_new, take.frames))
            rest = np.frombuffer(
                source.readframes(take.frames), np.int16
            ).reshape(-1, CHANNELS)
            source.rewind()
            kept = source.readframes(cut_old)
        done: list[Take] = []
        if cut_old / RATE >= MIN_SECONDS:
            with wave.open(str(take.path), "wb") as target:
                target.setnchannels(CHANNELS)
                target.setsampwidth(2)
                target.setframerate(RATE)
                target.writeframes(kept)
            done.append(
                Take(take.key, take.path, take.start, cut_old / RATE, take.overlong)
            )
        else:
            take.path.unlink(missing_ok=True)
        self._go_on(key, rest)
        return done

    def _go_on(self, key: Key | None, rest: np.ndarray) -> None:
        if key is not None and len(rest) and levels(rest).max(initial=0) > QUIET:
            self._write(rest)


def _longest_quiet(level: np.ndarray) -> tuple[int, int] | None:
    """The longest stretch of at least 0.15 s without sound, as frame indexes."""

    best, begin = None, None
    for index, value in enumerate([*level.tolist(), QUIET + 1]):
        if value <= QUIET:
            begin = index if begin is None else begin
        elif begin is not None:
            if index - begin >= 3 and (best is None or index - begin > best[1] - best[0]):
                best = (begin, index)
            begin = None
    return best


def read_wave(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        raw = source.readframes(source.getnframes())
    return np.frombuffer(raw, np.int16).reshape(-1, CHANNELS)
