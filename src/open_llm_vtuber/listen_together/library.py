"""Rinne's music folder: one mp3 per song she can listen to, plus an index.

Only the user's own computer has these files. They never go into git or the public
version (see ``.gitignore`` and ``publish/manifest.yaml``).
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable

from loguru import logger
import numpy as np

from . import align
from .takes import CHANNELS, RATE, Key, Song

INDEX_NAME = "歌单.json"
SAME_LENGTH = 2.0
NEAR_LENGTH = 20.0  # one recording on two sites can differ by an intro
KEEP_WAITING = 30  # days a half-heard song waits for its other half
_WIDE = str.maketrans('\\/:*?"<>|', "＼／：＊？＂＜＞｜")
_RESERVED = {"con", "prn", "aux", "nul", *(f"{n}{i}" for n in ("com", "lpt") for i in range(1, 10))}
_NO_WINDOW = 0x08000000 | 0x00004000  # no console, below-normal priority


def file_stem(key: Key) -> str:
    """The title Windows shows, with the signs a file name cannot have widened."""

    name = f"{key.artist} - {key.title}" if key.artist else key.title
    name = "".join(c for c in name.translate(_WIDE) if ord(c) >= 32)
    name = name.strip().rstrip(". ")[:150].rstrip(". ") or "没有标题"
    return f"_{name}" if name.casefold() in _RESERVED else name


def encode_mp3(samples, path: Path, key: Key) -> None:
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(RATE),
        "-ac", str(CHANNELS), "-i", "-", "-b:a", "128k",
        "-metadata", f"title={key.title}", "-metadata", f"artist={key.artist}",
        "-f", "mp3", str(path),
    ]
    subprocess.run(
        command, input=samples.tobytes(), check=True, capture_output=True,
        timeout=180, creationflags=_NO_WINDOW if os.name == "nt" else 0,
    )


def decode(path: Path) -> np.ndarray:
    """A saved song as ``align`` wants it."""

    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar",
         str(align.RATE), "-f", "s16le", "-"],
        check=True, capture_output=True, timeout=120,
        creationflags=_NO_WINDOW if os.name == "nt" else 0,
    )
    return np.frombuffer(result.stdout, "<i2").astype(np.float32) / 32768.0


class Library:
    """``add`` decides whether a finished recording is kept."""

    def __init__(
        self,
        folder: Path,
        *,
        encode: Callable = encode_mp3,
        decode: Callable = decode,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ) -> None:
        self.folder = Path(folder)
        self.waiting = self.folder / ".待定"
        self._encode, self._decode, self._now = encode, decode, now
        self._lock = threading.RLock()

    # -- index -----------------------------------------------------------------

    def _load(self) -> dict:
        path = self.folder / INDEX_NAME
        if not path.exists():
            return {"songs": {}, "waiting": {}, "other_names": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("songs", {})
        data.setdefault("waiting", {})
        data.setdefault("other_names", {})
        return data

    def _save(self, data: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / INDEX_NAME
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        for left in range(20, -1, -1):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:  # Someone is reading it this instant.
                if not left:
                    raise
                time.sleep(0.05)

    def _forget_deleted(self, data: dict) -> bool:
        """The user deleted the file by hand: remember that, never save it again."""

        changed = False
        for entry in data["songs"].values():
            if not entry.get("removed") and not (self.folder / entry["file"]).exists():
                entry["removed"] = True
                changed = True
        return changed

    def songs(self) -> dict[str, dict]:
        with self._lock:
            data = self._load()
            if self._forget_deleted(data):
                self._save(data)
            return {k: v for k, v in data["songs"].items() if not v.get("removed")}

    def refused(self, key: Key) -> bool:
        with self._lock:
            data = self._load()
            if self._forget_deleted(data):
                self._save(data)
            return bool(data["songs"].get(self._name(data, key), {}).get("removed"))

    # -- songs -----------------------------------------------------------------

    def find(self, key: Key) -> tuple[str, Path, float] | None:
        """Name, file and length of a song we have; only reads."""

        data = self._load()
        name = self._name(data, key)
        entry = data["songs"].get(name)
        if entry is None or entry.get("removed"):
            return None
        path = self.folder / entry["file"]
        return (name, path, float(entry["seconds"])) if path.exists() else None

    def wave(self, path: Path) -> np.ndarray:
        return self._decode(path)

    def knows(self, key: Key) -> bool:
        """We have it (or the user deleted it): do not record it again.

        The recording thread asks this, so it never waits for the lock, which
        is held while a song is compared and encoded.
        """

        data = self._load()
        entry = data["songs"].get(self._name(data, key))
        if entry is None:
            return False
        return bool(entry.get("removed")) or not entry.get("recheck")

    def heard(self, key: Key, seconds: float, start: str) -> str:
        """A song we have was played again; nothing was recorded."""

        with self._lock:
            data = self._load()
            self._forget_deleted(data)
            entry = data["songs"].get(self._name(data, key))
            if entry is None or entry.get("removed"):
                return "removed"
            entry["heard"] = entry.get("heard", 0) + 1
            entry["last_heard"] = self._now().isoformat(timespec="seconds")
            # It went on after our copy ends: ours may be only a part, so it is
            # recorded once more next time. Once per song, whatever comes of it.
            longer = seconds > entry["seconds"] + 5
            if start == "clean" and longer and not entry.get("checked"):
                entry["recheck"] = True
            self._save(data)
            return "heard"

    def add(self, key: Key, song: Song, samples) -> str:
        """Returns what happened: saved, replaced, heard, waiting or removed."""

        with self._lock:
            data = self._load()
            self._forget_deleted(data)
            self._drop_old_waiting(data)
            name = self._name(data, key)
            try:
                return self._add(data, name, key, song, samples)
            finally:
                self._save(data)

    @staticmethod
    def _name(data: dict, key: Key) -> str:
        """The song's name in the index.

        Kugou opening one of our own files, "USAO - Punish.mp3", reports only
        "Punish" and no artist: that is the song we already have.
        """

        name = file_stem(key).casefold()
        name = data["other_names"].get(name, name)
        if key.app == "kugou" and not key.artist and name not in data["songs"]:
            for known in data["songs"]:
                if known.endswith(f" - {name}"):
                    return known
        return name

    def _drop_old_waiting(self, data: dict) -> None:
        for name, held in list(data["waiting"].items()):
            age = self._now() - datetime.fromisoformat(held["date"])
            if age.days >= KEEP_WAITING:
                (self.waiting / held["file"]).unlink(missing_ok=True)
                del data["waiting"][name]

    def _add(self, data: dict, name: str, key: Key, song: Song, samples) -> str:
        entry, held = data["songs"].get(name), data["waiting"].get(name)
        if entry and entry.get("removed"):
            return "removed"
        matched = held is not None and abs(held["seconds"] - song.seconds) <= SAME_LENGTH
        known = entry["seconds"] if entry else 0.0
        if entry:
            entry["heard"] = entry.get("heard", 0) + 1
            entry["last_heard"] = self._now().isoformat(timespec="seconds")
            if song.complete or song.seconds > known + SAME_LENGTH:
                entry.pop("recheck", None)
                entry["checked"] = True
            if song.seconds <= known + SAME_LENGTH:
                return "heard"
        if not song.complete and not matched:
            if held is None or song.seconds > held["seconds"]:
                self.waiting.mkdir(parents=True, exist_ok=True)
                target = self.waiting / f"{file_stem(key)}.mp3"
                self._encode(self._cut(samples, song), target, key)
                data["waiting"][name] = {
                    "file": target.name, "seconds": round(song.seconds, 2),
                    "date": self._now().isoformat(timespec="seconds"),
                }
            return "waiting"
        twin = None if entry else self._twin(data, song, samples)
        if twin is not None:
            data["other_names"][name] = twin
            data["songs"][twin]["heard"] = data["songs"][twin].get("heard", 0) + 1
            if held:
                data["waiting"].pop(name)
                (self.waiting / held["file"]).unlink(missing_ok=True)
            logger.info("[陪听] 和《{}》是同一首，不另存", data["songs"][twin]["title"])
            return "same"
        target = self.folder / (entry["file"] if entry else f"{file_stem(key)}.mp3")
        temporary = self.folder / f".{file_stem(key)}.part"
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            self._encode(self._cut(samples, song), temporary, key)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        if held:
            data["waiting"].pop(name)
            (self.waiting / held["file"]).unlink(missing_ok=True)
        stamp = self._now().isoformat(timespec="seconds")
        data["songs"][name] = {
            "together": 0, "heard": 1, **(entry or {}),
            "title": key.title, "artist": key.artist, "app": key.app,
            "file": target.name, "seconds": round(song.seconds, 2),
            "saved": stamp, "last_heard": stamp,
        }
        logger.info("[陪听] 存好一首：{}（{:.0f} 秒）", target.name, song.seconds)
        return "replaced" if entry else "saved"

    def _twin(self, data: dict, song: Song, samples) -> str | None:
        """The saved song that is this same recording under another name."""

        new = None
        for name, entry in data["songs"].items():
            near = abs(entry["seconds"] - song.seconds) <= NEAR_LENGTH
            if entry.get("removed") or not near:
                continue
            if new is None:
                new = align.to_mono(self._cut(samples, song), RATE)
            try:
                if align.same_recording(new, self._decode(self.folder / entry["file"])):
                    return name
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("[陪听] 没法比较 {}：{}", entry["file"], exc)
        return None

    @staticmethod
    def _cut(samples, song: Song):
        return samples[int(song.begin * RATE) : int(song.end * RATE)]
