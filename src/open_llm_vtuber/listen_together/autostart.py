"""Turning the recorder on and off: its startup entry and the program itself.

``enable`` makes the music folder, writes a startup entry and starts the
recorder; ``disable`` asks the recorder to close and removes that entry. The
entry has its own name. A recorder someone set up by hand (``HAND_LINK``) is
never claimed, changed or removed, and while it exists nothing here acts.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from loguru import logger

from . import control
from .switch import forget_consent, music_folder, recorder_config, save_consent

STARTUP_FOLDER = "Microsoft/Windows/Start Menu/Programs/Startup"
OWN_LINK = "Rinne Listen Together.lnk"
HAND_LINK = "凛祢听歌.lnk"
# Set by tests: a trial copy with its own entry, window and lock.
INSTANCE = ""


def startup_folder() -> Path:
    return Path(os.environ.get("APPDATA", "")) / STARTUP_FOLDER


def own_link() -> Path:
    return startup_folder() / OWN_LINK.replace(".lnk", f"{INSTANCE}.lnk")


def hand_managed() -> bool:
    return (startup_folder() / HAND_LINK).is_file()


def command(root: Path) -> tuple[str, str, str]:
    """(program, arguments, working folder) of the startup entry."""

    root = Path(root).resolve()
    base = Path(getattr(sys, "_base_executable", None) or sys.executable)
    program = base.with_name("pythonw.exe")
    music = music_folder(root).resolve()
    arguments = [
        "-E", "-s", "-B", "-X", "utf8",
        str(root / "src" / "open_llm_vtuber" / "listen_together" / "start.py"),
        "--managed", "--folder", str(music), "--config", str(recorder_config(root)),
    ]
    if INSTANCE:
        arguments.append(f"--instance={INSTANCE}")  # it may start with "-"
    if sys.prefix != sys.base_prefix:
        arguments += ["--site", str(Path(sys.prefix) / "Lib" / "site-packages")]
    return str(program), subprocess.list2cmdline(arguments), str(music)


def _shell_link():
    import pythoncom
    from win32com.shell import shell

    pythoncom.CoInitialize()
    return pythoncom.CoCreateInstance(
        shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER,
        shell.IID_IShellLink,
    )


# The entry's description ends with its program: asking a shortcut for its
# target also converts file times, which is slow and can fail.
_DESCRIPTION = "Rinne - listen together | "


def read_link(path: Path) -> tuple[str, str, str] | None:
    import pythoncom

    if not path.is_file():
        return None
    try:
        link = _shell_link()
        link.QueryInterface(pythoncom.IID_IPersistFile).Load(str(path))
        program = link.GetDescription().removeprefix(_DESCRIPTION)
        return program, link.GetArguments(), link.GetWorkingDirectory()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪听] 启动项读不出来：{}", type(exc).__name__)
        return None


def _write_link(path: Path, program: str, arguments: str, folder: str) -> None:
    import pythoncom

    link = _shell_link()
    link.SetPath(program)
    link.SetArguments(arguments)
    link.SetWorkingDirectory(folder)
    link.SetDescription(_DESCRIPTION + program)
    path.parent.mkdir(parents=True, exist_ok=True)
    link.QueryInterface(pythoncom.IID_IPersistFile).Save(str(path), 0)


def _ours(path: Path) -> bool:
    found = read_link(path)
    return found is not None and "listen_together" in found[1]


def _start(path: Path) -> None:
    # Opened by Explorer, so that it stays when Rinne closes.
    subprocess.Popen(["explorer.exe", str(path)])


def ensure(root: Path) -> bool:
    """The entry points at this program and the recorder runs. False if not."""

    if hand_managed():
        return True
    try:
        music_folder(root).mkdir(parents=True, exist_ok=True)
        path, wanted = own_link(), command(root)
        if not Path(wanted[0]).is_file():
            raise OSError("pythonw_missing")
        current = read_link(path)
        if current != wanted:
            if current is not None:  # moved: the old copy must not stay
                control.ask_to_quit(INSTANCE, wait=20)
            _write_link(path, *wanted)
        if not control.running(INSTANCE):
            _start(path)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("[陪听] 录音小工具没能启动：{}", type(exc).__name__)
        return False


def remove() -> None:
    """Close our recorder and take away our startup entry."""

    if hand_managed():
        return
    # Closed first, whatever has become of the entry: it may be gone, unreadable
    # or locked. Only the recorder this program started has that window.
    if os.name == "nt":
        control.ask_to_quit(INSTANCE)
    try:
        path = own_link()
        if path.is_file() and _ours(path):
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("[陪听] 启动项没删掉：{}", type(exc).__name__)


def enable(root: Path, *, no_prompt: bool, language: str = "") -> bool:
    """The user agreed in the pop-up."""

    if hand_managed():
        return True
    save_consent(music_folder(root), no_prompt=no_prompt, language=language)
    return ensure(root)


def disable(root: Path) -> None:
    """The recordings stay; the user deletes them if they want to."""

    if hand_managed():
        return
    remove()
    music = music_folder(root)
    if music.is_dir():
        forget_consent(music)
