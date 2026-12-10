"""Share local recall models and lend them VRAM while it is available."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import wraps
from threading import RLock, Timer, current_thread
from time import perf_counter
from typing import Any

from loguru import logger

from .recall_vram import whole_card_memory

ON_DEMAND = "on_demand"
MIB = 1024 * 1024


@dataclass
class _RecallTrace:
    devices: set[str] = field(default_factory=set)
    min_free_mib: int | None = None
    vram_check_seconds: list[float] = field(default_factory=list)
    vram_error: str | None = None
    transfer_seconds: float = 0.0
    cuda_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "devices": sorted(self.devices),
            "min_free_mib": self.min_free_mib,
            "vram_check_seconds": self.vram_check_seconds,
            "vram_error": self.vram_error,
            "transfer_seconds": round(self.transfer_seconds, 4),
            "cuda_error": self.cuda_error,
        }


class RecallGpuRuntime:
    """Own one embedding and one reranker per warmed retrieval service."""

    def __init__(
        self,
        *,
        min_free_mib: int,
        idle_minutes: float,
        half_precision: bool,
    ) -> None:
        self.min_free_bytes = min_free_mib * MIB
        self.idle_seconds = idle_minutes * 60
        self.half_precision = half_precision
        self._lock = RLock()
        self._models: dict[tuple[str, str], _RecallModel] = {}
        self._timer: Timer | None = None
        self._deadline = 0.0
        self._cpu_only: ContextVar[bool] = ContextVar("recall_cpu_only", default=False)
        self._trace: ContextVar[_RecallTrace | None] = ContextVar(
            "recall_gpu_trace", default=None
        )

    @contextmanager
    def cpu_only(self) -> Iterator[None]:
        token = self._cpu_only.set(True)
        try:
            yield
        finally:
            self._cpu_only.reset(token)

    def model(self, kind: str, name: str, load_cpu: Callable[[], Any]) -> _RecallModel:
        with self._lock:
            key = (kind, name)
            if key not in self._models:
                self._models[key] = _RecallModel(self, load_cpu())
            return self._models[key]

    def retrieve(
        self, call: Callable[[], Any], fixed_devices: set[str] | None = None
    ) -> Any:
        trace = _RecallTrace()
        token = self._trace.set(trace)
        try:
            result = call()
            if (trace.cuda_error or trace.vram_error) and "cuda" in trace.devices:
                # A preceding CUDA operation may have influenced the ranking.
                # Recompute the whole result using the original CPU weights.
                with self.cpu_only():
                    result = call()
        finally:
            self._trace.reset(token)
        trace.devices.update(fixed_devices or ())
        stats = trace.as_dict()
        logger.info(
            "用力想设备：{}，搬运 {} 秒，全卡最少空余 {} MiB，"
            "显存读取错误 {}，CUDA 回退 {}",
            "/".join(stats["devices"]) or "cpu",
            stats["transfer_seconds"],
            stats["min_free_mib"],
            stats["vram_error"],
            stats["cuda_error"],
        )
        return replace(result, diagnostics={**result.diagnostics, "recall_gpu": stats})

    def release(self) -> None:
        """Drop the CUDA copies and keep the original full-precision CPU weights."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if any(model.gpu is not None for model in self._models.values()):
                for model in self._models.values():
                    model.gpu = None
                    model.gpu_bytes = 0
                self._empty_cache()

    @staticmethod
    def _empty_cache() -> None:
        import torch

        # Transformer copies can retain tensors through Python reference
        # cycles. Collect dropped copies before releasing allocator blocks.
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except RuntimeError as exc:
            logger.warning("用力想释放显存失败：{}", type(exc).__name__)

    def _schedule_release(self) -> None:
        self._deadline = perf_counter() + self.idle_seconds
        if self._timer is None:
            self._start_timer(self.idle_seconds)

    def _start_timer(self, seconds: float) -> None:
        self._timer = Timer(seconds, self._release_if_idle)
        self._timer.daemon = True
        self._timer.start()

    def _release_if_idle(self) -> None:
        with self._lock:
            if self._timer is not current_thread():
                return
            remaining = self._deadline - perf_counter()
            if remaining > 0:
                self._start_timer(remaining)
            else:
                self.release()

    def _has_memory(self, trace: _RecallTrace | None) -> bool:
        started = perf_counter()
        try:
            _, _, free_bytes = whole_card_memory()
        except (AttributeError, OSError) as exc:
            if trace is None:
                logger.warning("用力想读取全卡显存失败，回退 CPU：{}", exc)
            else:
                trace.vram_error = str(exc)
            return False
        finally:
            if trace is not None:
                trace.vram_check_seconds.append(perf_counter() - started)

        if trace is not None:
            free_mib = free_bytes // MIB
            if trace.min_free_mib is None or free_mib < trace.min_free_mib:
                trace.min_free_mib = free_mib
        # NVML's free counter leaves out driver-reserved memory and the CUDA weights we can
        # release. Credit only these tensors, excluding contexts, allocator
        # scratch space, and other components' allocations.
        owned = sum(item.gpu_bytes for item in self._models.values())
        return free_bytes + owned >= self.min_free_bytes

    def run(self, model: _RecallModel, call: Callable[[Any, str], Any]) -> Any:
        trace = self._trace.get()
        with self._lock:
            cpu_only = self._cpu_only.get() or (
                trace is not None and (trace.cuda_error or trace.vram_error)
            )
            if not cpu_only and self._has_memory(trace):
                import torch

                transfer_started = None
                cuda_error = None
                try:
                    if torch.cuda.is_available():
                        if model.gpu is None:
                            transfer_started = perf_counter()
                            model.load_gpu(self.half_precision)
                            if trace is not None:
                                trace.transfer_seconds += (
                                    perf_counter() - transfer_started
                                )
                            transfer_started = None
                        result = call(model.gpu, "cuda")
                        self._schedule_release()
                        if trace is not None:
                            trace.devices.add("cuda")
                        return result
                except RuntimeError as exc:
                    if not isinstance(exc, torch.cuda.OutOfMemoryError) and not any(
                        name in str(exc).lower()
                        for name in ("cuda", "cublas", "cudnn", "cusolver", "cusparse")
                    ):
                        raise
                    cuda_error = type(exc).__name__
                # Release after leaving the exception handler so its traceback
                # cannot still hold failed CUDA allocations.
                had_gpu = any(item.gpu is not None for item in self._models.values())
                self.release()
                if cuda_error:
                    if not had_gpu:
                        self._empty_cache()
                    if trace is None:
                        logger.warning("用力想 CUDA 回退 CPU：{}", cuda_error)
                    else:
                        trace.cuda_error = cuda_error
                        if transfer_started is not None:
                            trace.transfer_seconds += perf_counter() - transfer_started
            elif not cpu_only:
                # When the measurement fails or space runs low, release any
                # resident copies. A cold CPU fallback never calls torch.cuda.
                self.release()
            if trace is not None:
                trace.devices.add("cpu")
            return call(model.cpu, "cpu")


class _RecallModel:
    def __init__(self, runtime: RecallGpuRuntime, cpu: Any) -> None:
        self.runtime = runtime
        self.cpu = cpu
        self.gpu: Any | None = None
        self.gpu_bytes = 0

    def load_gpu(self, half_precision: bool) -> None:
        model = deepcopy(self.cpu)
        if half_precision:
            model.half()
        model.to("cuda")
        self.gpu_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*model.parameters(), *model.buffers())
        )
        self.gpu = model

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        return self.runtime.run(
            self,
            lambda model, device: model.encode(*args, **{**kwargs, "device": device}),
        )

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        return self.runtime.run(self, lambda model, _: model.predict(*args, **kwargs))


def trace_recall_gpu(method: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(method)
    def wrapped(service: Any, *args: Any, **kwargs: Any) -> Any:
        runtime = getattr(service, "_gpu_runtime", None)
        if runtime is None:
            return method(service, *args, **kwargs)
        fixed_devices = {
            device
            for device in (
                service.settings.embedding_device,
                service.settings.reranker_device,
            )
            if device in {"cpu", "cuda"}
        }
        return runtime.retrieve(lambda: method(service, *args, **kwargs), fixed_devices)

    return wrapped
