"""The small icon at the bottom right of the screen."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
from typing import Callable

import win32api
import win32con
import win32gui

from . import texts

# Shipped with the program, for a computer that has no picture of her.
ICON = Path(__file__).with_name("tray.ico")
_MESSAGE = win32con.WM_USER + 20
_PAUSE, _FOLDER, _QUIT = 1, 2, 4


def icon_from_picture(picture: Path, folder: Path) -> Path | None:
    """An .ico made once from her avatar (Windows wants that format)."""

    if not Path(picture).is_file():
        return ICON if ICON.is_file() else None
    target = folder / "tray.ico"
    if target.exists():
        return target
    try:
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(picture), "-vf",
             "crop='min(iw,ih)':'min(iw,ih)',scale=64:64", str(target)],
            check=True, capture_output=True, timeout=30, creationflags=0x08000000,
        )
        return target
    except (OSError, subprocess.SubprocessError):
        return None


class Tray:
    def __init__(
        self,
        *,
        icon: Path | None,
        folder: Path,
        status: Callable[[], str],
        paused: Callable[[], bool],
        set_paused: Callable[[bool], None],
        quit_app: Callable[[], None],
        language: str = "zh",
        class_name: str = "RinneListenTogetherTray",
    ) -> None:
        self._words = texts.of(language)
        self._folder, self._status, self._paused = folder, status, paused
        self._set_paused, self._quit = set_paused, quit_app
        self._text = ""
        restarted = win32gui.RegisterWindowMessage("TaskbarCreated")
        window = win32gui.WNDCLASS()
        window.hInstance = win32api.GetModuleHandle(None)
        window.lpszClassName = class_name
        window.lpfnWndProc = {
            _MESSAGE: self._mouse,
            restarted: self._added,
            win32con.WM_TIMER: self._refresh,
            win32con.WM_COMMAND: self._command,
            win32con.WM_DESTROY: self._destroyed,
        }
        name = win32gui.RegisterClass(window)
        self._window = win32gui.CreateWindow(
            name, self._words["name"], 0, 0, 0, 0, 0, 0, 0, window.hInstance, None
        )
        self._icon = self._load(icon)
        self._added()
        ctypes.windll.user32.SetTimer(ctypes.c_void_p(self._window), 1, 2000, None)

    @staticmethod
    def _load(icon: Path | None):
        if icon is not None:
            try:
                return win32gui.LoadImage(
                    0, str(icon), win32con.IMAGE_ICON, 0, 0,
                    win32con.LR_LOADFROMFILE | win32con.LR_DEFAULTSIZE,
                )
            except win32gui.error:
                pass
        return win32gui.LoadIcon(0, win32con.IDI_APPLICATION)

    def _data(self):
        flags = win32gui.NIF_ICON | win32gui.NIF_MESSAGE | win32gui.NIF_TIP
        return (self._window, 0, flags, _MESSAGE, self._icon, self._text[:120])

    def _added(self, *_):
        self._text = self._status()
        try:
            win32gui.Shell_NotifyIcon(win32gui.NIM_ADD, self._data())
        except win32gui.error:
            pass  # Explorer is not up yet; TaskbarCreated comes when it is.
        return 0

    def _refresh(self, *_):
        text = self._status()
        if text != self._text:
            self._text = text
            try:
                win32gui.Shell_NotifyIcon(win32gui.NIM_MODIFY, self._data())
            except win32gui.error:
                pass
        return 0

    def _mouse(self, _window, _message, _wparam, event):
        if event == win32con.WM_MOUSEMOVE:
            self._refresh()
        elif event in (win32con.WM_RBUTTONUP, win32con.WM_LBUTTONUP):
            self._menu()
        return 0

    def _menu(self) -> None:
        menu = win32gui.CreatePopupMenu()
        gray, text = win32con.MF_GRAYED, win32con.MF_STRING
        win32gui.AppendMenu(menu, text | gray, 0, self._status())
        win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
        label = self._words["resume" if self._paused() else "pause"]
        win32gui.AppendMenu(menu, text, _PAUSE, label)
        win32gui.AppendMenu(menu, text, _FOLDER, self._words["open"])
        win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
        win32gui.AppendMenu(menu, text, _QUIT, self._words["quit"])
        x, y = win32gui.GetCursorPos()
        win32gui.SetForegroundWindow(self._window)
        win32gui.TrackPopupMenu(
            menu, win32con.TPM_RIGHTBUTTON, x, y, 0, self._window, None
        )
        win32gui.PostMessage(self._window, win32con.WM_NULL, 0, 0)
        win32gui.DestroyMenu(menu)

    def _command(self, _window, _message, wparam, _lparam):
        choice = win32api.LOWORD(wparam)
        if choice == _PAUSE:
            self._set_paused(not self._paused())
            self._refresh()
        elif choice == _FOLDER:
            self._folder.mkdir(parents=True, exist_ok=True)
            os.startfile(self._folder)
        elif choice == _QUIT:
            win32gui.DestroyWindow(self._window)
        return 0

    def _destroyed(self, *_):
        self._quit()
        try:
            win32gui.Shell_NotifyIcon(win32gui.NIM_DELETE, (self._window, 0))
        except win32gui.error:
            pass
        win32gui.PostQuitMessage(0)
        return 0

    def run(self) -> None:
        win32gui.PumpMessages()

    def stop(self) -> None:
        win32gui.PostMessage(self._window, win32con.WM_COMMAND, _QUIT, 0)
