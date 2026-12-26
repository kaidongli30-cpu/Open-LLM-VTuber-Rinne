"""What Windows says is playing (title, artist, playing or paused), per app.

Talks to ``GlobalSystemMediaTransportControlsSessionManager`` through plain
WinRT vtable calls: the project has no WinRT package, and starting PowerShell
every second would be far too heavy for something that runs all day.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, WINFUNCTYPE, byref, c_int32, c_uint32, c_void_p, c_wchar_p
from dataclasses import dataclass
import time
from uuid import UUID

PLAYING, PAUSED = 4, 5
_CLASS = "Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager"
_STATICS = UUID("2050c4ee-11a0-57de-aed7-c97c70338245").bytes_le
_ASYNC_INFO = UUID("00000036-0000-0000-c000-000000000046").bytes_le


@dataclass(frozen=True)
class Media:
    app: str
    title: str
    artist: str
    playing: bool


class _Ref:
    """One owned COM pointer, released when it goes away."""

    def __init__(self, pointer: int | None) -> None:
        if not pointer:
            raise OSError("null WinRT object")
        self.pointer = pointer

    def _method(self, slot: int, *types):
        table = ctypes.cast(self.pointer, POINTER(POINTER(c_void_p))).contents
        return WINFUNCTYPE(c_int32, c_void_p, *types)(table[slot])

    def call(self, slot: int, *args, types=()) -> None:
        result = self._method(slot, *types)(self.pointer, *args)
        if result < 0:
            raise OSError(f"WinRT 0x{result & 0xFFFFFFFF:08X}")

    def get(self, slot: int, *args, types=()) -> "_Ref":
        out = c_void_p()
        self.call(slot, *args, byref(out), types=(*types, POINTER(c_void_p)))
        return _Ref(out.value)

    def number(self, slot: int) -> int:
        out = c_int32()
        self.call(slot, byref(out), types=(POINTER(c_int32),))
        return out.value

    def query(self, iid: bytes) -> "_Ref":
        return self.get(0, iid, types=(ctypes.c_char_p,))

    def __del__(self) -> None:
        pointer, self.pointer = getattr(self, "pointer", None), None
        if pointer:
            table = ctypes.cast(pointer, POINTER(POINTER(c_void_p))).contents
            WINFUNCTYPE(c_uint32, c_void_p)(table[2])(pointer)


class MediaReader:
    """Create and use it on one thread (it joins the multithreaded apartment)."""

    def __init__(self) -> None:
        self._winrt = ctypes.WinDLL("combase")
        self._winrt.WindowsGetStringRawBuffer.restype = c_wchar_p
        self._winrt.WindowsGetStringRawBuffer.argtypes = [c_void_p, c_void_p]
        self._winrt.WindowsDeleteString.argtypes = [c_void_p]
        self._winrt.WindowsCreateString.argtypes = [c_wchar_p, c_uint32, c_void_p]
        self._winrt.RoGetActivationFactory.argtypes = [c_void_p, ctypes.c_char_p, c_void_p]
        self._winrt.RoInitialize(1)
        name, factory = c_void_p(), c_void_p()
        self._winrt.WindowsCreateString(_CLASS, len(_CLASS), byref(name))
        try:
            result = self._winrt.RoGetActivationFactory(name, _STATICS, byref(factory))
        finally:
            self._winrt.WindowsDeleteString(name)
        if result < 0:
            raise OSError(f"no media sessions: 0x{result & 0xFFFFFFFF:08X}")
        self._manager = self._wait(_Ref(factory.value).get(6))

    def _wait(self, operation: _Ref, timeout: float = 3.0) -> _Ref:
        info, end = operation.query(_ASYNC_INFO), time.monotonic() + timeout
        while (status := info.number(7)) == 0:
            if time.monotonic() > end:
                raise TimeoutError("media sessions")
            time.sleep(0.005)
        if status != 1:
            raise OSError(f"media sessions: async status {status}")
        return operation.get(8)

    def _text(self, item: _Ref, slot: int) -> str:
        text = c_void_p()
        item.call(slot, byref(text), types=(POINTER(c_void_p),))
        try:
            return self._winrt.WindowsGetStringRawBuffer(text, None) or ""
        finally:
            self._winrt.WindowsDeleteString(text)

    def read(self) -> list[Media]:
        sessions, found = self._manager.get(7), []
        for index in range(sessions.number(7)):
            try:
                session = sessions.get(6, index, types=(c_uint32,))
                app = self._text(session, 6)
                properties = self._wait(session.get(7))
                found.append(
                    Media(
                        app=app,
                        title=self._text(properties, 6).strip(),
                        artist=self._text(properties, 9).strip(),
                        playing=session.get(9).number(7) == PLAYING,
                    )
                )
            except (OSError, TimeoutError):
                continue  # A session can vanish between the list and the read.
        return found
