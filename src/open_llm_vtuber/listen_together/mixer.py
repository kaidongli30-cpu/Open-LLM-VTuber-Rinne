"""The volume sliders of one program, as in the Windows volume mixer."""

from __future__ import annotations

import sys

# comtypes joins an apartment on import; see loopback.py.
if "comtypes" not in sys.modules:
    sys.coinit_flags = 0

from ctypes import POINTER, byref, c_float, c_int, c_uint32, c_void_p, cast
from ctypes import c_wchar_p
import ctypes
from pathlib import PureWindowsPath

from comtypes import CLSCTX_ALL, COMMETHOD, GUID, HRESULT, CoCreateInstance
from comtypes import CoInitializeEx, IUnknown


def _skip(name: str):
    return COMMETHOD([], HRESULT, name)


class _Volume(IUnknown):  # ISimpleAudioVolume
    _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
    _methods_ = [
        COMMETHOD([], HRESULT, "SetMasterVolume", (["in"], c_float, "level"),
                  (["in"], c_void_p, "context")),
        COMMETHOD([], HRESULT, "GetMasterVolume", (["in"], POINTER(c_float), "level")),
    ]


class _Control(IUnknown):  # IAudioSessionControl2
    _iid_ = GUID("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
    _methods_ = [
        *map(_skip, (
            "GetState", "GetDisplayName", "SetDisplayName", "GetIconPath",
            "SetIconPath", "GetGroupingParam", "SetGroupingParam",
            "RegisterAudioSessionNotification", "UnregisterAudioSessionNotification",
            "GetSessionIdentifier",
        )),
        COMMETHOD([], HRESULT, "GetSessionInstanceIdentifier",
                  (["in"], POINTER(c_void_p), "name")),
        COMMETHOD([], HRESULT, "GetProcessId", (["in"], POINTER(c_uint32), "pid")),
    ]


class _Sessions(IUnknown):  # IAudioSessionEnumerator
    _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetCount", (["in"], POINTER(c_int), "n")),
        COMMETHOD([], HRESULT, "GetSession", (["in"], c_int, "i"),
                  (["in"], POINTER(POINTER(IUnknown)), "session")),
    ]


class _Manager(IUnknown):  # IAudioSessionManager2
    _iid_ = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
    _methods_ = [
        _skip("GetAudioSessionControl"), _skip("GetSimpleAudioVolume"),
        COMMETHOD([], HRESULT, "GetSessionEnumerator",
                  (["in"], POINTER(POINTER(_Sessions)), "sessions")),
    ]


class _Device(IUnknown):  # IMMDevice
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"),
                  (["in"], c_uint32, "context"), (["in"], c_void_p, "params"),
                  (["in"], POINTER(c_void_p), "out")),
    ]


class _Devices(IUnknown):  # IMMDeviceCollection
    _iid_ = GUID("{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetCount", (["in"], POINTER(c_uint32), "n")),
        COMMETHOD([], HRESULT, "Item", (["in"], c_uint32, "i"),
                  (["in"], POINTER(POINTER(_Device)), "device")),
    ]


class _Enumerator(IUnknown):  # IMMDeviceEnumerator
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [
        COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "flow"),
                  (["in"], c_uint32, "states"),
                  (["in"], POINTER(POINTER(_Devices)), "devices")),
    ]


class Slider:
    def __init__(self, name: str, volume) -> None:
        self.name, self._volume = name, volume

    def get(self) -> float:
        level = c_float()
        self._volume.GetMasterVolume(byref(level))
        return level.value

    def set(self, level: float) -> None:
        self._volume.SetMasterVolume(max(0.0, min(1.0, level)), None)


def _program(pid: int) -> str:
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        text, size = ctypes.create_unicode_buffer(1024), c_uint32(1024)
        done = kernel.QueryFullProcessImageNameW(c_void_p(handle), 0, text, byref(size))
        return PureWindowsPath(text.value).name.casefold() if done else ""
    finally:
        kernel.CloseHandle(c_void_p(handle))


def _instance_name(control) -> str:
    raw = c_void_p()
    control.GetSessionInstanceIdentifier(byref(raw))
    try:
        # The end changes with every start of the program; the rest does not.
        return (cast(raw, c_wchar_p).value or "").rsplit("|", 1)[0]
    finally:
        ctypes.windll.ole32.CoTaskMemFree(raw)


def controls(program: str) -> list[Slider]:
    """Every slider of the programs whose file name contains ``program``."""

    try:
        CoInitializeEx(0)
    except OSError:
        pass  # this thread already has its apartment
    enumerator = CoCreateInstance(
        GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"), _Enumerator, CLSCTX_ALL
    )
    devices, count = POINTER(_Devices)(), c_uint32()
    enumerator.EnumAudioEndpoints(0, 1, byref(devices))  # speakers and headphones in use
    devices.GetCount(byref(count))
    found: list[Slider] = []
    for index in range(count.value):
        device, out = POINTER(_Device)(), c_void_p()
        devices.Item(index, byref(device))
        device.Activate(byref(_Manager._iid_), CLSCTX_ALL, None, byref(out))
        manager = cast(out, POINTER(_Manager))
        sessions, number = POINTER(_Sessions)(), c_int()
        manager.GetSessionEnumerator(byref(sessions))
        sessions.GetCount(byref(number))
        for place in range(number.value):
            unknown, pid = POINTER(IUnknown)(), c_uint32()
            sessions.GetSession(place, byref(unknown))
            control = unknown.QueryInterface(_Control)
            try:
                control.GetProcessId(byref(pid))
            except OSError:
                continue
            if pid.value and program in _program(pid.value):
                found.append(
                    Slider(_instance_name(control), unknown.QueryInterface(_Volume))
                )
    return found
