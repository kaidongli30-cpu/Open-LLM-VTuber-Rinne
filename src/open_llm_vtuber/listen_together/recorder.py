"""The background program that keeps the songs the user plays.

Turning 陪听 on writes a startup entry that runs ``start.py`` (``--managed``);
by hand:  pythonw -m src.open_llm_vtuber.listen_together.recorder
(with the base Python's pythonw: the one in .venv opens a console window)
It listens to the music programs in ``programs.PLAYERS`` only, with or without
Rinne running, and needs nothing from the backend.
"""

from __future__ import annotations

import os

# Before numpy loads: its math library would set memory aside for every core.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import ctypes
import faulthandler
from datetime import datetime, timedelta
import json
from pathlib import Path
import queue
import shutil
import threading
import time

from loguru import logger
import yaml

from . import control, switch, texts
from .judge import make_judge
from .library import Library
from .loopback import Stream
from .media_info import MediaReader
from .programs import (
    APPS, RECORDER_MUTEX, FOLDER, ROOT, ensure_ffmpeg, find_programs,
    needs_judging, now_playing,
)
from .takes import Cutter, Key, Take, analyse, read_wave

TICK = 0.1
KEEP_UNJUDGED = timedelta(days=3)
MIN_FREE = 5 * 1024**3


class Keeper(threading.Thread):
    """Turns finished takes into songs, away from the recording thread."""

    def __init__(self, library: Library, judge, unjudged: Path) -> None:
        super().__init__(name="keeper", daemon=True)
        self.library, self.judge, self.unjudged = library, judge, unjudged
        self.takes: queue.Queue[Take | None] = queue.Queue()
        self.last = ""
        self.closing = False  # leaving: nothing is sent out to be judged

    def run(self) -> None:
        while True:
            try:
                take = self.takes.get(timeout=600)
            except queue.Empty:
                self.retry()
                continue
            if take is None:
                return
            try:
                self.keep(take)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[陪听] 这一首没存成：{}：{}", type(exc).__name__, exc)
                take.path.unlink(missing_ok=True)

    def keep(self, take: Take) -> str:
        key = take.key
        if take.path is None:
            return self._note(key, self.library.heard(key, take.seconds, take.start))
        if self.library.refused(key):
            take.path.unlink(missing_ok=True)
            return self._note(key, "removed")
        wanted = True
        if needs_judging(key.app):
            wanted = None if self.closing else self.judge(key.title)
        if wanted is None:
            self._put_aside(take)
            return self._note(key, "unjudged")
        if not wanted:
            take.path.unlink(missing_ok=True)
            return self._note(key, "not_music")
        samples = read_wave(take.path)
        song = analyse(samples, take.start)
        # A take cut off at the length limit has no known end.
        if song is not None and take.overlong and song.end >= take.seconds - 1:
            song = None
        result = "no_song" if song is None else self.library.add(key, song, samples)
        take.path.unlink(missing_ok=True)
        return self._note(key, result)

    def _note(self, key: Key, result: str) -> str:
        logger.info("[陪听] {}：{}", result, key.title)
        self.last = f"{result}:{key.title}"
        return result

    def _put_aside(self, take: Take) -> None:
        self.unjudged.mkdir(parents=True, exist_ok=True)
        target = self.unjudged / take.path.name
        if take.path != target:
            os.replace(take.path, target)
        target.with_suffix(".json").write_text(
            json.dumps(
                {"app": take.key.app, "title": take.key.title,
                 "artist": take.key.artist, "start": take.start,
                 "seconds": take.seconds, "overlong": take.overlong,
                 "date": datetime.now().isoformat(timespec="seconds")},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def retry(self) -> None:
        """Ask again about videos that could not be judged yet."""

        for note in sorted(self.unjudged.glob("*.json")):
            sound = note.with_suffix(".wav")
            data = json.loads(note.read_text(encoding="utf-8"))
            old = datetime.now() - datetime.fromisoformat(data["date"]) > KEEP_UNJUDGED
            if old or not sound.exists():
                sound.unlink(missing_ok=True)
                note.unlink()
                continue
            if self.judge(data["title"]) is None:
                return
            key = Key(data["app"], data["title"], data["artist"])
            self.keep(Take(key, sound, data["start"], data["seconds"], data["overlong"]))
            note.unlink(missing_ok=True)


class Recorder(threading.Thread):
    """Reads titles and sound; everything COM stays on this one thread."""

    def __init__(
        self, folder: Path, keeper: Keeper, language: str = "zh"
    ) -> None:
        super().__init__(name="recorder", daemon=True)
        self.folder, self.keeper = Path(folder), keeper
        self.language = language
        self.scratch = self.folder / ".录制中"
        self.settings = self.folder / ".设置.json"
        self.stopping = threading.Event()
        self.paused = self._read_paused()
        self.now_recording = self.already_have = ""
        self.trouble = ""

    def _read_paused(self) -> bool:
        try:
            return bool(json.loads(self.settings.read_text(encoding="utf-8"))["paused"])
        except (OSError, ValueError, KeyError):
            return False

    def set_paused(self, value: bool) -> None:
        self.paused = value
        self.folder.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps({"paused": value}), encoding="utf-8")

    def status(self) -> str:
        words = texts.of(self.language)
        if self.paused:
            return words["paused"]
        if self.trouble:
            return words[self.trouble]
        if self.now_recording:
            return words["recording"].format(self.now_recording)
        if self.already_have:
            return words["have"].format(self.already_have)
        return words["waiting"]

    def run(self) -> None:
        for left in self.scratch.glob("*.wav"):
            left.unlink(missing_ok=True)  # Cut off by a shutdown: never whole.
        while not self.stopping.is_set():
            try:
                self._listen()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[陪听] 录音停了一下，马上重来：{}：{}", type(exc).__name__, exc)
                self.trouble = "retrying"
                self.stopping.wait(10)

    def _listen(self) -> None:
        reader = MediaReader()
        streams: dict[str, tuple[int, Stream]] = {}
        cutters: dict[str, Cutter] = {}
        media: dict[str, tuple[Key | None, bool]] = {}
        last: dict[str, tuple[int, Key]] = {}  # titles read from a window
        next_media = next_programs = 0.0
        try:
            while not self.stopping.wait(TICK if streams else 1.0):
                now = time.monotonic()
                if now >= next_programs:
                    next_programs = now + 5
                    self._programs(streams, cutters)
                if streams and now >= next_media:
                    next_media = now + 0.5
                    found = {app: pid for app, (pid, _) in streams.items()}
                    media = now_playing(reader, found, last)
                current = have = ""
                for app in list(streams):
                    key, playing = media.get(app, (None, False))
                    cutter = cutters[app]
                    stream = streams[app][1]
                    for take in cutter.feed(now, key, playing, stream.read()):
                        logger.info(
                            "[陪听] 收到一段：{}，{:.0f} 秒，开头 {}，累计断 {} 次",
                            take.key.title, take.seconds, take.start, stream.gaps,
                        )
                        self.keeper.takes.put(take)
                    if cutter.recording is not None:
                        current = cutter.recording.title
                    if cutter.already_have is not None:
                        have = cutter.already_have.title
                self.now_recording, self.already_have = current, have
        finally:
            for app, (_, stream) in streams.items():
                stream.close()
                for take in cutters[app].finish():
                    self.keeper.takes.put(take)

    def _programs(self, streams, cutters) -> None:
        full = shutil.disk_usage(self.folder.anchor).free < MIN_FREE
        self.trouble = "full" if full else ""
        found = {} if self.paused or full else find_programs()
        for app in [a for a, (pid, _) in streams.items() if found.get(a) != pid]:
            streams.pop(app)[1].close()
            for take in cutters.pop(app).finish():
                self.keeper.takes.put(take)
        for app, pid in found.items():
            if app not in streams:
                try:
                    streams[app] = (pid, Stream(pid))
                except (OSError, TimeoutError) as exc:
                    logger.warning("[陪听] 还录不了 {}：{}", app, exc)
                    continue
                cutters[app] = Cutter(
                    self.scratch, self.keeper.library.knows,
                    by_ear=bool(APPS[app].window),
                )


def _wanted(folder: Path, config: Path) -> bool:
    """A managed copy stays only while the user agreed and the switch is on."""

    from ..config_manager.agent import MediaAnalysisConfig

    try:
        data = yaml.safe_load(config.read_text(encoding="utf-8"))
        media = data["character_config"]["agent_config"].get("media_analysis") or {}
    except Exception:  # noqa: BLE001 - an unreadable file turns nothing off
        media = {}
    default = MediaAnalysisConfig.model_fields["listen_enabled"].default
    enabled = media.get("listen_enabled", default)
    return enabled is True and bool(switch.consent(folder))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--config", type=Path, default=ROOT / "conf.yaml")
    parser.add_argument("--picture", type=Path, default=ROOT / "avatars" / "rinne.jpg")
    # Set in the startup entry the settings switch writes; see ``autostart``.
    parser.add_argument("--managed", action="store_true")
    parser.add_argument("--instance", default="")  # a trial copy, for tests
    parser.add_argument("--site")  # read by ``start.py``
    options = parser.parse_args()

    if options.managed and not _wanted(options.folder, options.config):
        return 0
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex = kernel.CreateMutexW(None, False, RECORDER_MUTEX + options.instance)
    if ctypes.get_last_error() == 183:  # already running
        return 0
    options.folder.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(
        options.folder / ".日志.txt", rotation="1 MB", retention=2, encoding="utf-8"
    )

    # Nobody sees this program's errors: leave word of how it ended.
    crash = open(options.folder / ".崩溃.txt", "a", encoding="utf-8")
    faulthandler.enable(crash)

    from .tray import Tray, icon_from_picture

    if not ensure_ffmpeg():
        logger.error("[陪听] 找不到 ffmpeg，歌存不下来")
    # A copy set up by hand stays in Chinese.
    language = texts.language_of(options.folder) if options.managed else "zh"
    library = Library(options.folder)
    keeper = Keeper(
        library, make_judge(options.config, options.folder), options.folder / ".等判断"
    )
    recorder = Recorder(options.folder, keeper, language)
    keeper.start()
    recorder.start()
    tray = Tray(
        icon=icon_from_picture(options.picture, options.folder / ".图标"),
        folder=options.folder,
        status=recorder.status,
        paused=lambda: recorder.paused,
        set_paused=recorder.set_paused,
        quit_app=recorder.stopping.set,
        language=language,
        class_name=(
            control.window_class(options.instance) if options.managed
            else "RinneListenTogetherTray" + options.instance
        ),
    )
    logger.info("[陪听] 开始等歌")
    try:
        tray.run()
    except Exception as exc:
        logger.error("[陪听] 小图标出错，要关了：{}：{}", type(exc).__name__, exc)
        recorder.stopping.set()
    keeper.closing = True
    recorder.join(10)
    keeper.takes.put(None)
    keeper.join(15 if options.managed else 60)
    logger.info("[陪听] 退出了")
    kernel.CloseHandle(ctypes.c_void_p(mutex))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
