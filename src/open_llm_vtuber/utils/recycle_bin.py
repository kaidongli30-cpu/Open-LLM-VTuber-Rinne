"""Move one file to the Windows Recycle Bin without extra dependencies.

The desktop settings pages let the user delete memory files and library files.
They must stay recoverable, so deletion goes through the shell's own
``SHFileOperationW`` with ``FOF_ALLOWUNDO`` instead of ``os.remove``. Other
platforms have no shared Recycle Bin API, so deletion is refused there.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

FO_DELETE = 0x0003
FOF_SILENT = 0x0004
FOF_NOCONFIRMATION = 0x0010
FOF_ALLOWUNDO = 0x0040
FOF_NOERRORUI = 0x0400
# Ask before a file would be destroyed instead of recycled (for example a file
# larger than the bin). This flag partially overrides FOF_NOCONFIRMATION.
FOF_WANTNUKEWARNING = 0x4000
MAX_SHELL_PATH = 259


class RecycleBinError(OSError):
    """The file was not moved to the Recycle Bin; ``str(exc)`` is a fixed code."""


def recycle_bin_available() -> bool:
    return sys.platform == "win32"


def send_to_recycle_bin(path: str | os.PathLike[str]) -> None:
    """Recycle exactly one existing file or folder, or raise RecycleBinError."""

    target = Path(path)
    if not target.is_absolute():
        raise RecycleBinError("path_not_absolute")
    text = str(target)
    if "*" in text or "?" in text or "\x00" in text:
        # The shell treats these as wildcards; never let one path match more.
        raise RecycleBinError("path_has_wildcard")
    if len(text) > MAX_SHELL_PATH:
        raise RecycleBinError("path_too_long")
    if not os.path.lexists(target):
        raise RecycleBinError("path_missing")
    if not recycle_bin_available():
        raise RecycleBinError("recycle_bin_unavailable")

    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", ctypes.c_void_p),
            ("pTo", ctypes.c_void_p),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", ctypes.c_void_p),
        ]

    # pFrom is a list of names ended by an extra NUL; the buffer adds the last.
    source = ctypes.create_unicode_buffer(text + "\x00")
    operation = SHFILEOPSTRUCTW()
    operation.hwnd = None
    operation.wFunc = FO_DELETE
    operation.pFrom = ctypes.addressof(source)
    operation.pTo = None
    operation.fFlags = (
        FOF_ALLOWUNDO
        | FOF_NOCONFIRMATION
        | FOF_SILENT
        | FOF_NOERRORUI
        | FOF_WANTNUKEWARNING
    )
    shell_file_operation = ctypes.windll.shell32.SHFileOperationW
    shell_file_operation.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
    shell_file_operation.restype = ctypes.c_int
    result = shell_file_operation(ctypes.byref(operation))
    if result != 0:
        raise RecycleBinError(f"shell_error_{result}")
    if operation.fAnyOperationsAborted:
        raise RecycleBinError("aborted")
    if os.path.lexists(target):
        raise RecycleBinError("still_exists")


__all__ = ["RecycleBinError", "recycle_bin_available", "send_to_recycle_bin"]
