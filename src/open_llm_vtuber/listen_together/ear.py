"""What is sounding right now, for the backend while “陪听” is on (MON-337 B).

A thread of its own: Windows audio must not run on the backend's event loop.
Nothing is written to disk; only the last seconds are kept in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time

from loguru import logger
import numpy as np

from .takes import QUIET, Key

RATE = 16_000
KEEP_SECONDS = 40
FORGET_AFTER = 1.5  # seconds without sound: the next sound is another place


@dataclass(frozen=True)
class Heard:
    key: Key
    playing: bool
    sound: np.ndarray  # mono int16 at RATE, the newest sample last
    at: float  # time.monotonic() of the newest sample

    def last(self, seconds: float) -> np.ndarray:
        return self.sound[-int(seconds * RATE) :]


class _Tail:
    """The last seconds of one program."""

    def __init__(self) -> None:
        self.blocks: list[np.ndarray] = []
        self.left = np.zeros(0, np.float32)
        self.at = self.loud_at = 0.0

    def add(self, stereo: np.ndarray, now: float) -> None:
        if not len(stereo):
            return
        mono = np.concatenate([self.left, stereo.astype(np.float32).mean(axis=1)])
        usable = len(mono) // 3 * 3
        self.left = mono[usable:]
        block = mono[:usable].reshape(-1, 3).mean(axis=1)
        if not len(block):
            return
        if np.sqrt((block**2).mean()) > QUIET:
            if now - self.loud_at > FORGET_AFTER:
                self.blocks = []
            self.loud_at = now
        self.blocks.append(block.astype(np.int16))
        self.at = now
        while sum(map(len, self.blocks)) - len(self.blocks[0]) > KEEP_SECONDS * RATE:
            self.blocks.pop(0)


class Ear:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._tails: dict[str, _Tail] = {}
        self._media: dict[str, tuple[Key | None, bool]] = {}
        self._app = ""

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if not self.running:
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(self._stop,), name="listen-ear", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread = None
        with self._lock:
            self._tails, self._media, self._app = {}, {}, ""

    def heard(self) -> Heard | None:
        """The song she would notice: the one that plays and can be heard."""

        now = time.monotonic()
        with self._lock:
            def sounding(app: str) -> bool:
                key, playing = self._media.get(app, (None, False))
                tail = self._tails.get(app)
                return bool(key and playing and tail and now - tail.loud_at < 3)

            if not sounding(self._app):
                self._app = next(filter(sounding, self._media), self._app)
            key, _ = self._media.get(self._app, (None, False))
            tail = self._tails.get(self._app)
            if key is None or tail is None:
                return None
            sound = (
                np.concatenate(tail.blocks) if tail.blocks else np.zeros(0, np.int16)
            )
            return Heard(key, sounding(self._app), sound, tail.at)

    def _run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self._listen(stop)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[陪听] 听不到电脑的声音，过会儿再试：{}", type(exc).__name__)
                stop.wait(10)

    def _listen(self, stop: threading.Event) -> None:
        # Imported here: loading them prepares Windows audio for this thread.
        from .loopback import Stream
        from .media_info import MediaReader
        from .programs import find_programs, now_playing

        reader, streams, last = MediaReader(), {}, {}
        next_media = next_programs = 0.0
        try:
            while not stop.wait(0.1 if streams else 1.0):
                now = time.monotonic()
                if now >= next_programs:
                    next_programs = now + 5
                    found = find_programs()
                    for app in [a for a, (p, _) in streams.items() if found.get(a) != p]:
                        streams.pop(app)[1].close()
                    for app, pid in found.items():
                        if app not in streams:
                            streams[app] = (pid, Stream(pid))
                if now >= next_media:
                    next_media = now + 0.5
                    pids = {app: pid for app, (pid, _) in streams.items()}
                    media = now_playing(reader, pids, last)
                    with self._lock:
                        if not stop.is_set():
                            self._media = {a: media.get(a, (None, False)) for a in streams}
                for app, (_, stream) in streams.items():
                    sound = stream.read()
                    with self._lock:
                        if not stop.is_set():
                            self._tails.setdefault(app, _Tail()).add(sound, now)
        finally:
            for _, stream in streams.values():
                stream.close()
