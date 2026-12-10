"""Read PotPlayer's playback state through its window-message remote API.

Message numbers were measured on PotPlayer 64-bit 26.01.14 (2026-10-31):
``WM_USER`` + 0x5004 position in ms, 0x5002 total length, 0x5006 status
(-1 stopped / 1 paused / 2 playing); 0x6020 makes PotPlayer send the full
path of the playing file back as UTF-8 through ``WM_COPYDATA``. The volume
messages 0x5000 (read) and 0x5001 (set, 0-100) were not measured.

Every call runs on one private worker thread, so the message-only receiver
window is always pumped by the thread that created it. Only ``ctypes`` is
used; tests replace the Win32 backend with a fake.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import sys
import time

WINDOW_CLASS = "PotPlayer64"
WM_USER = 0x0400
WM_COPYDATA = 0x004A

POT_GET_VOLUME = 0x5000
POT_SET_VOLUME = 0x5001
POT_GET_TOTAL_TIME = 0x5002
POT_GET_CURRENT_TIME = 0x5004
POT_GET_PLAY_STATUS = 0x5006
POT_GET_PLAYFILE_NAME = 0x6020

STATUS_STOPPED = -1
STATUS_PAUSED = 1
STATUS_PLAYING = 2

TITLE_SUFFIX = " - PotPlayer"


@dataclass(frozen=True)
class PlayerSnapshot:
    """One reading of the player; ``found`` is False when no window exists."""

    found: bool
    status: int = STATUS_STOPPED
    position_ms: int = 0
    total_ms: int = 0
    title: str = ""
    path: str = ""

    @property
    def playing(self) -> bool:
        return self.found and self.status == STATUS_PLAYING

    @property
    def paused(self) -> bool:
        return self.found and self.status == STATUS_PAUSED

    @property
    def title_name(self) -> str:
        """File name shown in the window title ("<name> - PotPlayer")."""

        if self.title.endswith(TITLE_SUFFIX):
            return self.title[: -len(TITLE_SUFFIX)].strip()
        return ""


NOT_FOUND = PlayerSnapshot(found=False)


def decode_copydata_path(raw: bytes | None) -> str:
    """PotPlayer answers 0x6020 with a UTF-8 path, sometimes NUL-terminated."""

    if not raw:
        return ""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ""
    return text.split("\x00", 1)[0].strip()


class Win32Backend:
    """Thin ctypes wrapper. Only constructed on Windows."""

    SMTO_ABORTIFHUNG = 0x0002
    HWND_MESSAGE = -3

    def __init__(self, timeout_ms: int = 500) -> None:
        import ctypes
        import ctypes.wintypes as wt

        self._ctypes = ctypes
        self._wt = wt
        self.timeout_ms = timeout_ms
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        lresult = ctypes.c_ssize_t
        self._wndproc_type = ctypes.WINFUNCTYPE(
            lresult, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM
        )

        class COPYDATASTRUCT(ctypes.Structure):
            _fields_ = [
                ("dwData", ctypes.c_size_t),
                ("cbData", wt.DWORD),
                ("lpData", ctypes.c_void_p),
            ]

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wt.UINT),
                ("lpfnWndProc", self._wndproc_type),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wt.HINSTANCE),
                ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE),
                ("hbrBackground", wt.HBRUSH),
                ("lpszMenuName", wt.LPCWSTR),
                ("lpszClassName", wt.LPCWSTR),
            ]

        self._copydata_type = COPYDATASTRUCT
        user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
        user32.FindWindowW.restype = wt.HWND
        user32.IsWindow.argtypes = [wt.HWND]
        user32.IsWindow.restype = wt.BOOL
        user32.SendMessageTimeoutW.argtypes = [
            wt.HWND,
            wt.UINT,
            wt.WPARAM,
            wt.LPARAM,
            wt.UINT,
            wt.UINT,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        user32.SendMessageTimeoutW.restype = lresult
        user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        user32.DefWindowProcW.restype = lresult
        user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        user32.RegisterClassW.restype = wt.ATOM
        user32.CreateWindowExW.argtypes = [
            wt.DWORD,
            wt.LPCWSTR,
            wt.LPCWSTR,
            wt.DWORD,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wt.HWND,
            wt.HMENU,
            wt.HINSTANCE,
            wt.LPVOID,
        ]
        user32.CreateWindowExW.restype = wt.HWND
        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wt.MSG),
            wt.HWND,
            wt.UINT,
            wt.UINT,
            wt.UINT,
        ]
        user32.PeekMessageW.restype = wt.BOOL
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
        kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wt.HMODULE
        self._user32 = user32
        self._kernel32 = kernel32
        self._received: list[bytes] = []
        self._receiver = None
        self._wndproc = self._wndproc_type(self._on_message)
        self._wndclass = WNDCLASSW

    def _on_message(self, hwnd, msg, wparam, lparam):
        if msg == WM_COPYDATA and lparam:
            data = self._ctypes.cast(
                lparam, self._ctypes.POINTER(self._copydata_type)
            ).contents
            raw = (
                self._ctypes.string_at(data.lpData, data.cbData)
                if data.cbData and data.lpData
                else b""
            )
            self._received.append(raw)
            return 1
        return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def find_window(self, class_name: str) -> int:
        return int(self._user32.FindWindowW(class_name, None) or 0)

    def is_window(self, hwnd: int) -> bool:
        return bool(hwnd) and bool(self._user32.IsWindow(hwnd))

    def send(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int | None:
        """SendMessage with a timeout; None when PotPlayer did not answer."""

        result = self._ctypes.c_size_t(0)
        ok = self._user32.SendMessageTimeoutW(
            hwnd,
            msg,
            wparam,
            lparam,
            self.SMTO_ABORTIFHUNG,
            self.timeout_ms,
            self._ctypes.byref(result),
        )
        if not ok:
            return None
        value = result.value
        # LRESULT is signed: -1 (stopped) arrives as the maximum unsigned value.
        if value >= 1 << (8 * self._ctypes.sizeof(self._ctypes.c_size_t) - 1):
            value -= 1 << (8 * self._ctypes.sizeof(self._ctypes.c_size_t))
        return int(value)

    def window_text(self, hwnd: int) -> str:
        buffer = self._ctypes.create_unicode_buffer(1024)
        self._user32.GetWindowTextW(hwnd, buffer, 1024)
        return buffer.value

    def _ensure_receiver(self) -> int:
        if self._receiver and self._user32.IsWindow(self._receiver):
            return int(self._receiver)
        instance = self._kernel32.GetModuleHandleW(None)
        wndclass = self._wndclass()
        wndclass.lpfnWndProc = self._wndproc
        wndclass.hInstance = instance
        wndclass.lpszClassName = "RinneWatchTogetherReceiver"
        self._user32.RegisterClassW(self._ctypes.byref(wndclass))
        parent = self._wt.HWND(self.HWND_MESSAGE % (1 << 64))
        self._receiver = self._user32.CreateWindowExW(
            0,
            wndclass.lpszClassName,
            "rinne-watch",
            0,
            0,
            0,
            0,
            0,
            parent,
            None,
            instance,
            None,
        )
        return int(self._receiver or 0)

    def _pump(self, seconds: float) -> None:
        message = self._wt.MSG()
        end = time.monotonic() + seconds
        while time.monotonic() < end and not self._received:
            while self._user32.PeekMessageW(self._ctypes.byref(message), None, 0, 0, 1):
                self._user32.TranslateMessage(self._ctypes.byref(message))
                self._user32.DispatchMessageW(self._ctypes.byref(message))
            if not self._received:
                time.sleep(0.01)

    def request_copydata(self, hwnd: int, command: int) -> bytes | None:
        receiver = self._ensure_receiver()
        if not receiver:
            return None
        self._received.clear()
        if self.send(hwnd, WM_USER, command, receiver) is None:
            return None
        # The reply usually arrives during the send itself (a sent message is
        # dispatched while we wait); pump briefly in case it was posted later.
        self._pump(0.3)
        return self._received[-1] if self._received else None


class PotPlayerClient:
    """Read-only (plus volume) access to the running PotPlayer."""

    def __init__(self, backend=None) -> None:
        self._backend = backend
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="potplayer"
        )
        self._hwnd = 0

    def _get_backend(self):
        if self._backend is None:
            if sys.platform != "win32":
                return None
            self._backend = Win32Backend()
        return self._backend

    def _window(self) -> int:
        backend = self._get_backend()
        if backend is None:
            return 0
        if self._hwnd and backend.is_window(self._hwnd):
            return self._hwnd
        self._hwnd = backend.find_window(WINDOW_CLASS)
        return self._hwnd

    def _pot(self, hwnd: int, command: int, value: int = 0) -> int | None:
        return self._get_backend().send(hwnd, WM_USER, command, value)

    def snapshot_sync(self, include_path: bool = False) -> PlayerSnapshot:
        hwnd = self._window()
        if not hwnd:
            return NOT_FOUND
        status = self._pot(hwnd, POT_GET_PLAY_STATUS)
        position = self._pot(hwnd, POT_GET_CURRENT_TIME)
        total = self._pot(hwnd, POT_GET_TOTAL_TIME)
        if status is None or position is None or total is None:
            # A hung or closing player counts as absent for this reading.
            self._hwnd = 0
            return NOT_FOUND
        if status == 0xFFFFFFFF:
            # A 32-bit -1 that was zero-extended still means "stopped".
            status = STATUS_STOPPED
        backend = self._get_backend()
        path = ""
        if include_path:
            path = decode_copydata_path(
                backend.request_copydata(hwnd, POT_GET_PLAYFILE_NAME)
            )
        return PlayerSnapshot(
            found=True,
            status=int(status),
            position_ms=max(0, int(position)),
            total_ms=max(0, int(total)),
            title=backend.window_text(hwnd),
            path=path,
        )

    def get_volume_sync(self) -> int | None:
        hwnd = self._window()
        if not hwnd:
            return None
        value = self._pot(hwnd, POT_GET_VOLUME)
        if value is None or not 0 <= value <= 100:
            return None
        return int(value)

    def set_volume_sync(self, value: int) -> bool:
        hwnd = self._window()
        if not hwnd:
            return False
        value = max(0, min(100, int(value)))
        return self._pot(hwnd, POT_SET_VOLUME, value) is not None

    async def _run(self, function, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, function, *args)

    async def snapshot(self, include_path: bool = False) -> PlayerSnapshot:
        return await self._run(self.snapshot_sync, include_path)

    async def get_volume(self) -> int | None:
        return await self._run(self.get_volume_sync)

    async def set_volume(self, value: int) -> bool:
        return await self._run(self.set_volume_sync, value)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
