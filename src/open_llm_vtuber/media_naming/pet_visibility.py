# Copied from MON-138 integrations/astrbot_plugin_rinne_private/desktop_visibility.py.
# MON-138 merge may consolidate these copies.
"""Read-only Win32 desktop visibility. Minimized windows still count."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import PureWindowsPath

PET_NAMES = frozenset({"open-llm-vtuber-rinne.exe", "open-llm-vtuber-electron.exe"})


def visible_pet_window(process_name, visible, rect):
    return (
        PureWindowsPath(process_name).name.casefold() in PET_NAMES
        and bool(visible)
        and rect[2] > rect[0]
        and rect[3] > rect[1]
    )


def desktop_visible():
    if os.name != "nt":
        raise OSError("win32_visibility_unavailable")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [
        wintypes.HWND,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    found, errors = [], []

    @enum_proc
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True  # A window can disappear while enumerating.
        if rect.right <= rect.left or rect.bottom <= rect.top:
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        handle = kernel32.OpenProcess(0x1000, False, pid.value)
        if not handle:
            # Protected system windows are routinely inaccessible.
            return True
        try:
            name = ctypes.create_unicode_buffer(32768)
            length = wintypes.DWORD(len(name))
            if kernel32.QueryFullProcessImageNameW(
                handle, 0, name, ctypes.byref(length)
            ):
                if visible_pet_window(
                    name.value, True, (rect.left, rect.top, rect.right, rect.bottom)
                ):
                    found.append(True)
        except Exception as exc:
            errors.append(exc)
        finally:
            kernel32.CloseHandle(handle)
        return True

    if not user32.EnumWindows(visit, 0) or errors:
        raise OSError("desktop_visibility_failed")
    return bool(found)
