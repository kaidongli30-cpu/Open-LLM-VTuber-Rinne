"""Asking the recorder that this program set up to close, and waiting until it has.

Only the standard library: the desktop client runs this file with the bundled
Python before it updates or moves the program, and the backend imports it.

A recorder that someone set up by hand runs under other names and is never
touched from here.

    python control.py [--instance NAME] [--wait SECONDS]
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import time

WINDOW_CLASS = "RinneListenTogetherManaged"
WM_CLOSE = 0x0010


def window_class(instance: str = "") -> str:
    """``instance`` keeps a trial copy apart from the one in use."""

    return WINDOW_CLASS + instance


def _user32():
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user.FindWindowW.restype = wintypes.HWND
    user.PostMessageW.argtypes = [
        wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    ]
    user.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
    ]
    return user


def _kernel32():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    return kernel


def running(instance: str = "") -> bool:
    return bool(_user32().FindWindowW(window_class(instance), None))


def ask_to_quit(instance: str = "", wait: float = 0.0, *, force: bool = True) -> bool:
    """True when no recorder of ours is left (or, with no wait, was only asked).

    It saves the song it holds before it leaves. One that is still there after
    ``wait`` seconds is ended, unless ``force`` is off.
    """

    user = _user32()
    window = user.FindWindowW(window_class(instance), None)
    if not window:
        return True
    owner = wintypes.DWORD()
    user.GetWindowThreadProcessId(window, ctypes.byref(owner))
    kernel = _kernel32()
    # SYNCHRONIZE | PROCESS_TERMINATE, opened before asking so the number cannot
    # come to mean another program.
    process = kernel.OpenProcess(0x00100000 | 0x0001, False, owner.value)
    try:
        user.PostMessageW(window, WM_CLOSE, 0, 0)
        if wait <= 0:
            return True
        if not process:
            end = time.monotonic() + wait
            while time.monotonic() < end and running(instance):
                time.sleep(0.2)
            return not running(instance)
        if kernel.WaitForSingleObject(process, int(wait * 1000)) == 0:
            return True
        if not force:
            return False
        kernel.TerminateProcess(process, 1)
        return kernel.WaitForSingleObject(process, 5000) == 0
    finally:
        if process:
            kernel.CloseHandle(process)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="")
    parser.add_argument("--wait", type=float, default=30.0)
    options = parser.parse_args()
    return 0 if ask_to_quit(options.instance, options.wait) else 1


if __name__ == "__main__":
    raise SystemExit(main())
