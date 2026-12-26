"""Record the sound of one program only (Windows process loopback).

Other programs, the microphone and Rinne's own voice are never in it, and it
works the same with headphones.

Windows keeps only 30 ms of this sound whatever buffer is asked for (measured
12-22), so every stream has its own thread that is woken for each packet.
"""

from __future__ import annotations

import sys

# comtypes joins an apartment on import; process loopback needs the MTA.
if "comtypes" not in sys.modules:
    sys.coinit_flags = 0

import ctypes
from ctypes import POINTER, Structure, byref, c_int, c_uint32, c_ushort, c_void_p
from ctypes import c_longlong, c_wchar_p, sizeof
import threading

from comtypes import COMMETHOD, COMObject, CoInitializeEx, GUID, HRESULT, IUnknown
import numpy as np

RATE = 48_000
CHANNELS = 2
_FRAME = CHANNELS * 2
# LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM | SRC_DEFAULT_QUALITY
_FLAGS = 0x00020000 | 0x00040000 | 0x80000000 | 0x08000000


class _WaveFormat(Structure):
    _pack_ = 1
    _fields_ = [
        ("tag", c_ushort), ("channels", c_ushort), ("rate", c_uint32),
        ("bytes_per_second", c_uint32), ("align", c_ushort), ("bits", c_ushort),
        ("extra", c_ushort),
    ]


class _Activation(Structure):
    _fields_ = [("type", c_int), ("pid", c_uint32), ("mode", c_int)]


class _PropVariant(Structure):
    _fields_ = [
        ("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
        ("size", c_uint32), ("data", c_void_p),
    ]


class _IAgileObject(IUnknown):
    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_ = []


class _IAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetActivateResult",
                  (["in"], POINTER(ctypes.c_long), "hr"),
                  (["in"], POINTER(POINTER(IUnknown)), "unk")),
    ]


class _ICompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [
        COMMETHOD([], HRESULT, "ActivateCompleted",
                  (["in"], POINTER(_IAsyncOperation), "op")),
    ]


class _Handler(COMObject):
    _com_interfaces_ = [_ICompletionHandler, _IAgileObject]

    def __init__(self) -> None:
        super().__init__()
        self.done = threading.Event()

    def ActivateCompleted(self, this, op=None):
        self.done.set()
        return 0


class _IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize", (["in"], c_int, "share"),
                  (["in"], c_uint32, "flags"), (["in"], c_longlong, "duration"),
                  (["in"], c_longlong, "period"),
                  (["in"], POINTER(_WaveFormat), "format"),
                  (["in"], c_void_p, "session")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["in"], POINTER(c_uint32), "n")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["in"], c_void_p, "n")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["in"], c_void_p, "n")),
        COMMETHOD([], HRESULT, "IsFormatSupported", (["in"], c_int, "a"),
                  (["in"], c_void_p, "b"), (["in"], c_void_p, "c")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["in"], c_void_p, "a")),
        COMMETHOD([], HRESULT, "GetDevicePeriod", (["in"], c_void_p, "a"),
                  (["in"], c_void_p, "b")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], c_void_p, "h")),
        COMMETHOD([], HRESULT, "GetService", (["in"], POINTER(GUID), "iid"),
                  (["in"], POINTER(c_void_p), "out")),
    ]


class _ICaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer", (["in"], POINTER(c_void_p), "data"),
                  (["in"], POINTER(c_uint32), "n"),
                  (["in"], POINTER(c_uint32), "flags"),
                  (["in"], c_void_p, "a"), (["in"], c_void_p, "b")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], c_uint32, "n")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["in"], POINTER(c_uint32), "n")),
    ]


class Stream:
    """A running recording of ``pid`` and its child processes."""

    def __init__(self, pid: int) -> None:
        self._blocks: list[np.ndarray] = []
        self.gaps = 0  # times Windows said some sound was lost before a packet
        self._lock = threading.Lock()
        self._stop, self._ready = threading.Event(), threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, args=(pid,), name=f"loopback-{pid}", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(10):
            self._stop.set()
            raise TimeoutError("process loopback")
        if self._error is not None:
            raise OSError(str(self._error)) from self._error

    def read(self) -> np.ndarray:
        """Everything since the last call, as ``(frames, 2)`` int16."""

        if self._error is not None:
            raise OSError(str(self._error)) from self._error
        with self._lock:
            blocks, self._blocks = self._blocks, []
        return np.concatenate(blocks) if blocks else np.zeros((0, CHANNELS), np.int16)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(3)

    def _run(self, pid: int) -> None:
        kernel = ctypes.WinDLL("kernel32")
        kernel.CreateEventW.restype = c_void_p
        kernel.WaitForSingleObject.argtypes = [c_void_p, c_uint32]
        kernel.CloseHandle.argtypes = [c_void_p]
        event = kernel.CreateEventW(None, False, False, None)
        try:
            CoInitializeEx(0)
            client, capture = self._open(pid, event)
            self._ready.set()
            while not self._stop.is_set():
                kernel.WaitForSingleObject(event, 200)
                self._drain(capture)
            client.Stop()
        except Exception as exc:  # noqa: BLE001  (handed to the caller)
            self._error = exc
            self._ready.set()
        finally:
            kernel.CloseHandle(event)

    def _open(self, pid: int, event: int):
        params = _Activation(1, pid, 0)
        variant = _PropVariant(
            65, 0, 0, 0, sizeof(params), ctypes.cast(byref(params), c_void_p).value
        )
        handler = _Handler()
        callback = handler.QueryInterface(_ICompletionHandler)
        operation = POINTER(_IAsyncOperation)()
        activate = ctypes.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
        activate.argtypes = [c_wchar_p, POINTER(GUID), c_void_p, c_void_p, c_void_p]
        activate.restype = HRESULT
        activate(
            "VAD\\Process_Loopback", byref(_IAudioClient._iid_), byref(variant),
            callback, byref(operation),
        )
        if not handler.done.wait(5):
            raise TimeoutError("process loopback")
        result, unknown = ctypes.c_long(), POINTER(IUnknown)()
        operation.GetActivateResult(byref(result), byref(unknown))
        if result.value < 0:
            raise OSError(f"process loopback 0x{result.value & 0xFFFFFFFF:08X}")
        client = unknown.QueryInterface(_IAudioClient)
        wave = _WaveFormat(1, CHANNELS, RATE, RATE * _FRAME, _FRAME, 16, 0)
        client.Initialize(0, _FLAGS, 0, 0, byref(wave), None)
        client.SetEventHandle(event)
        raw = c_void_p()
        client.GetService(byref(_ICaptureClient._iid_), byref(raw))
        capture = ctypes.cast(raw, POINTER(_ICaptureClient))
        client.Start()
        return client, capture

    def _drain(self, capture) -> None:
        blocks, waiting = [], c_uint32()
        capture.GetNextPacketSize(byref(waiting))
        while waiting.value:
            data, count, flags = c_void_p(), c_uint32(), c_uint32()
            capture.GetBuffer(byref(data), byref(count), byref(flags), None, None)
            self.gaps += flags.value & 1
            if flags.value & 2:  # Windows says: this packet is silence.
                blocks.append(np.zeros((count.value, CHANNELS), np.int16))
            else:
                raw = ctypes.string_at(data, count.value * _FRAME)
                blocks.append(np.frombuffer(raw, np.int16).reshape(-1, CHANNELS))
            capture.ReleaseBuffer(count.value)
            capture.GetNextPacketSize(byref(waiting))
        if blocks:
            with self._lock:
                self._blocks += blocks
