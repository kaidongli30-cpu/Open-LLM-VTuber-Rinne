"""The music programs, and what they are playing."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil

from .takes import Key

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / "Rinne_musics" / "听过的歌"


@dataclass(frozen=True)
class MusicApp:
    """One supported desktop music program.

    ``program`` is part of its process file name. ``session`` is part of the
    name of its Windows media session; a program that reports none has
    ``window`` instead, the class of the window whose title is "song - artist".
    All of these must be read off an installed copy, never guessed.
    """

    key: str
    program: str
    session: str = ""
    window: str = ""
    named_artist: bool = True  # its media session's artist is the song's
    judge_title: bool = False  # it also plays videos that are not music


PLAYERS = (
    MusicApp("kugou", "kugou", "kugou"),
    MusicApp(
        "bilibili", "哔哩哔哩", "bilibili", named_artist=False, judge_title=True
    ),
    MusicApp("qqmusic", "qqmusic.exe", "qqmusic.exe"),
    MusicApp("netease", "cloudmusic.exe", window="OrpheusBrowserHost"),
)
APPS = {player.key: player for player in PLAYERS}


def needs_judging(app: str) -> bool:
    """Ask whether the title is music before keeping or listening."""

    player = APPS.get(app)
    return player is not None and player.judge_title


def ensure_ffmpeg() -> bool:
    """Songs are written and read with ffmpeg.

    An installed copy has none on PATH; the voice pack carries one. It goes to
    the end of PATH, so an ffmpeg of the user's own still comes first.
    """

    if shutil.which("ffmpeg"):
        return True
    runtimes = [os.environ.get("RINNE_RUNTIME_ROOT"), ROOT.parent]
    for runtime in filter(None, runtimes):
        folder = Path(runtime) / "voice" / "runtime"
        if (folder / "ffmpeg.exe").is_file():
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(folder)
            return True
    return False


class _Process(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
        ("heap", ctypes.c_size_t), ("module", wintypes.DWORD),
        ("threads", wintypes.DWORD), ("parent", wintypes.DWORD),
        ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
        ("name", ctypes.c_wchar * 260),
    ]


def _processes() -> dict[int, tuple[str, int]]:
    """Every process: its file name and its parent."""

    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Process)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Process)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    entry, seen = _Process(size=ctypes.sizeof(_Process)), {}
    more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
    while more:
        seen[entry.pid] = (entry.name.casefold(), entry.parent)
        more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    kernel.CloseHandle(snapshot)
    return seen


def find_programs() -> dict[str, int]:
    """The top process of each music program that is open."""

    seen = _processes()
    found: dict[str, int] = {}
    for pid, (name, parent) in seen.items():
        for player in PLAYERS:
            program = player.program
            if program in name and program not in seen.get(parent, ("", 0))[0]:
                found.setdefault(player.key, pid)
    return found


# Held by the recorder for as long as it runs.
RECORDER_MUTEX = "RinneListenTogetherRecorder"


def recorder_running(mutex: str = RECORDER_MUTEX) -> bool:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenMutexW.restype = ctypes.c_void_p
    handle = kernel.OpenMutexW(0x100000, False, mutex)  # SYNCHRONIZE
    if handle:
        kernel.CloseHandle(ctypes.c_void_p(handle))
    return bool(handle)


def window_titles(window_class: str) -> list[tuple[int, str]]:
    """(process, title) of every window of one class, hidden ones included."""

    user = ctypes.WinDLL("user32")
    each_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.EnumWindows.argtypes = [each_type, wintypes.LPARAM]
    user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
    ]
    found: list[tuple[int, str]] = []

    def each(window, _):
        name = ctypes.create_unicode_buffer(256)
        user.GetClassNameW(window, name, len(name))
        if name.value == window_class:
            title, pid = ctypes.create_unicode_buffer(512), wintypes.DWORD()
            user.GetWindowTextW(window, title, len(title))
            user.GetWindowThreadProcessId(window, ctypes.byref(pid))
            found.append((pid.value, title.value))
        return True

    user.EnumWindows(each_type(each), 0)
    return found


def _window_song(player: MusicApp) -> Key | None:
    """The song in the program's window title, when a window shows one."""

    processes: dict[int, tuple[str, int]] = {}
    for pid, title in window_titles(player.window):
        # A song's own name may hold " - " too: the artist is after the last one.
        song, _, artist = title.rpartition(" - ")
        if not (song.strip() and artist.strip()):
            continue
        processes = processes or _processes()
        if player.program in processes.get(pid, ("", 0))[0]:
            return Key(player.key, song.strip(), artist.strip())
    return None


def now_playing(
    reader, found: dict[str, int] | None = None, last: dict | None = None
) -> dict[str, tuple[Key | None, bool]]:
    """What each program shows: its title and whether it plays.

    A program without a media session shows only a title, in its window.
    ``found`` names the open ones, and ``last`` (kept by the caller) holds the
    song seen last, as such a title may not stay. A title alone counts as
    playing here: whether it can be heard is for the listener to say.
    """

    result: dict[str, tuple[Key | None, bool]] = {}
    for item in reader.read():
        for player in PLAYERS:
            app = player.key
            if player.session and player.session in item.app.casefold() and item.title:
                artist = item.artist if player.named_artist else ""
                key = Key(app, item.title, artist)
                if app not in result or item.playing:
                    result[app] = (key, item.playing)
    for player in PLAYERS:
        if not player.window:
            continue
        app, pid = player.key, (found or {}).get(player.key)
        held = None if last is None else last.get(app)
        if held is not None and held[0] != pid:  # closed or opened again
            del last[app]
            held = None
        if pid is None:
            continue
        key = _window_song(player) or (None if held is None else held[1])
        if key is not None:
            result[app] = (key, True)
            if last is not None:
                last[app] = (pid, key)
    return result
