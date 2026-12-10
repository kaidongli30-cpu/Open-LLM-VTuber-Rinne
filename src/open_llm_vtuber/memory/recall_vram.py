"""Read whole-adapter framebuffer usage without creating a CUDA context."""

from __future__ import annotations

import atexit
import ctypes
import sys
from functools import cache


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


def _check(status: int, operation: str) -> None:
    if status:
        raise OSError(f"{operation}: NVML error {status}")


@cache
def _open_adapter() -> tuple[ctypes.CDLL, ctypes.c_void_p]:
    if sys.platform == "win32":
        library = ctypes.CDLL(r"C:\Windows\System32\nvml.dll")
    elif sys.platform == "linux":
        library = ctypes.CDLL("libnvidia-ml.so.1")
    else:
        raise OSError("NVML is unavailable on this platform")

    _check(library.nvmlInit_v2(), "nvmlInit_v2")
    try:
        count = ctypes.c_uint()
        _check(
            library.nvmlDeviceGetCount_v2(ctypes.byref(count)), "nvmlDeviceGetCount_v2"
        )
        if count.value != 1:
            # NVML and CUDA can enumerate adapters differently. Without a
            # single adapter, we cannot check the intended CUDA device first.
            raise OSError(f"Expected one NVML adapter, found {count.value}")
        device = ctypes.c_void_p()
        _check(
            library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)),
            "nvmlDeviceGetHandleByIndex_v2",
        )
        library.nvmlDeviceGetMemoryInfo_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_NvmlMemory),
        ]
    except (AttributeError, OSError):
        library.nvmlShutdown()
        raise
    atexit.register(library.nvmlShutdown)
    return library, device


def whole_card_memory() -> tuple[int, int, int]:
    """Return total, used, and free bytes as reported by NVML v2."""
    library, device = _open_adapter()
    memory = _NvmlMemory(version=ctypes.sizeof(_NvmlMemory) | (2 << 24))
    _check(
        library.nvmlDeviceGetMemoryInfo_v2(device, ctypes.byref(memory)),
        "nvmlDeviceGetMemoryInfo_v2",
    )
    if memory.total == 0 or memory.used + memory.free > memory.total:
        raise OSError("Invalid NVML framebuffer counters")
    return memory.total, memory.used, memory.free
