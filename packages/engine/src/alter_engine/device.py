"""Best-effort native runtime facts with explicit provenance.

This module reports what the operating system and available runtimes expose.
It does not infer a model-fit verdict or treat a recommended memory limit as
free memory.
"""

from __future__ import annotations

import importlib
import platform
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

ProbeSource = Literal["measured", "reported", "default", "unknown"]
PROBE_SCHEMA_VERSION = "1.0"
DEFAULT_PROBE_TIMEOUT_MS = 750


@dataclass(frozen=True)
class SourcedValue:
    value: Any
    source: ProbeSource
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"value": self.value, "source": self.source}
        if self.detail is not None:
            result["detail"] = self.detail
        return result


@dataclass(frozen=True)
class NativeDeviceProbe:
    """Serializable snapshot from the local native runtime."""

    platform_name: SourcedValue
    machine: SourcedValue
    cpu_available: SourcedValue
    ram_total_bytes: SourcedValue
    ram_available_bytes: SourcedValue
    cuda_available: SourcedValue
    cuda_free_bytes: SourcedValue
    cuda_total_bytes: SourcedValue
    cuda_name: SourcedValue
    cuda_compute_capability: SourcedValue
    mps_available: SourcedValue
    mps_recommended_max_bytes: SourcedValue
    mps_allocated_bytes: SourcedValue
    elapsed_ms: SourcedValue
    timed_out: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": PROBE_SCHEMA_VERSION,
            "runtime": "native",
            "platform": self.platform_name.as_dict(),
            "machine": self.machine.as_dict(),
            "backends": {
                "cpu": {
                    "available": self.cpu_available.as_dict(),
                    "ramTotalBytes": self.ram_total_bytes.as_dict(),
                    "ramAvailableBytes": self.ram_available_bytes.as_dict(),
                },
                "cuda": {
                    "available": self.cuda_available.as_dict(),
                    "freeBytes": self.cuda_free_bytes.as_dict(),
                    "totalBytes": self.cuda_total_bytes.as_dict(),
                    "name": self.cuda_name.as_dict(),
                    "computeCapability": self.cuda_compute_capability.as_dict(),
                },
                "mps": {
                    "available": self.mps_available.as_dict(),
                    "recommendedMaxBytes": self.mps_recommended_max_bytes.as_dict(),
                    "allocatedBytes": self.mps_allocated_bytes.as_dict(),
                },
            },
            "elapsedMs": self.elapsed_ms.as_dict(),
            "timedOut": self.timed_out,
            "notes": [
                "Values are local runtime reports. Available memory can change after the probe.",
                "MPS recommendedMaxBytes is a recommended working-set ceiling, not free memory.",
                "This probe does not establish model compatibility or guarantee that a model will fit.",
            ],
        }


def _known(value: Any, source: ProbeSource, detail: str | None = None) -> SourcedValue:
    return SourcedValue(value=value, source=source, detail=detail)


def _unknown(detail: str) -> SourcedValue:
    return SourcedValue(value=None, source="unknown", detail=detail)


def _empty_probe(elapsed_ms: float, detail: str, *, timed_out: bool) -> NativeDeviceProbe:
    unknown = _unknown(detail)
    return NativeDeviceProbe(
        platform_name=unknown,
        machine=unknown,
        cpu_available=unknown,
        ram_total_bytes=unknown,
        ram_available_bytes=unknown,
        cuda_available=unknown,
        cuda_free_bytes=unknown,
        cuda_total_bytes=unknown,
        cuda_name=unknown,
        cuda_compute_capability=unknown,
        mps_available=unknown,
        mps_recommended_max_bytes=unknown,
        mps_allocated_bytes=unknown,
        elapsed_ms=_known(elapsed_ms, "measured"),
        timed_out=timed_out,
    )


def _probe_once() -> NativeDeviceProbe:
    platform_name = _known(platform.system(), "reported")
    machine = _known(platform.machine(), "reported")
    cpu_available = _known(True, "measured")
    ram_total: SourcedValue = _unknown("psutil is not installed or RAM could not be queried.")
    ram_available: SourcedValue = _unknown("psutil is not installed or RAM could not be queried.")
    try:
        psutil = importlib.import_module("psutil")
        memory = psutil.virtual_memory()
        if isinstance(memory.total, int) and memory.total > 0:
            ram_total = _known(memory.total, "reported")
        if isinstance(memory.available, int) and memory.available >= 0:
            ram_available = _known(memory.available, "measured")
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError):
        pass

    unavailable_torch = "PyTorch is unavailable, so this backend could not be queried."
    cuda_available: SourcedValue = _unknown(unavailable_torch)
    cuda_free: SourcedValue = _unknown(unavailable_torch)
    cuda_total: SourcedValue = _unknown(unavailable_torch)
    cuda_name: SourcedValue = _unknown(unavailable_torch)
    cuda_capability: SourcedValue = _unknown(unavailable_torch)
    mps_available: SourcedValue = _unknown(unavailable_torch)
    mps_recommended: SourcedValue = _unknown(unavailable_torch)
    mps_allocated: SourcedValue = _unknown(unavailable_torch)
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError):
        torch = None

    if torch is not None:
        try:
            cuda = getattr(torch, "cuda", None)
            if cuda is None or not callable(getattr(cuda, "is_available", None)):
                cuda_available = _unknown("PyTorch does not expose the CUDA availability API.")
            else:
                has_cuda = bool(cuda.is_available())
                cuda_available = _known(has_cuda, "reported")
                if has_cuda:
                    try:
                        free_bytes, total_bytes = cuda.mem_get_info()
                        if isinstance(free_bytes, int) and free_bytes >= 0:
                            cuda_free = _known(free_bytes, "measured")
                        if isinstance(total_bytes, int) and total_bytes > 0:
                            cuda_total = _known(total_bytes, "reported")
                    except (AttributeError, OSError, RuntimeError, TypeError):
                        cuda_free = _unknown("PyTorch reported CUDA, but free memory could not be queried.")
                        cuda_total = _unknown("PyTorch reported CUDA, but total memory could not be queried.")
                    try:
                        properties = cuda.get_device_properties(0)
                        name = getattr(properties, "name", None)
                        if isinstance(name, str) and name:
                            cuda_name = _known(name, "reported")
                        major = getattr(properties, "major", None)
                        minor = getattr(properties, "minor", None)
                        if isinstance(major, int) and isinstance(minor, int):
                            cuda_capability = _known(f"{major}.{minor}", "reported")
                    except (AttributeError, OSError, RuntimeError, TypeError):
                        pass
                else:
                    detail = "CUDA is not available through this PyTorch runtime."
                    cuda_free = _unknown(detail)
                    cuda_total = _unknown(detail)
                    cuda_name = _unknown(detail)
                    cuda_capability = _unknown(detail)
        except (AttributeError, OSError, RuntimeError, TypeError):
            cuda_available = _unknown("PyTorch failed while querying CUDA.")

        try:
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            if mps_backend is None or not callable(getattr(mps_backend, "is_available", None)):
                mps_available = _unknown("PyTorch does not expose the MPS availability API.")
            else:
                has_mps = bool(mps_backend.is_available())
                mps_available = _known(has_mps, "reported")
                if has_mps:
                    mps_api = getattr(torch, "mps", None)
                    recommended = getattr(mps_api, "recommended_max_memory", None)
                    if callable(recommended):
                        try:
                            amount = recommended()
                            if isinstance(amount, int) and amount > 0:
                                mps_recommended = _known(amount, "reported")
                        except (OSError, RuntimeError, TypeError):
                            mps_recommended = _unknown("MPS did not return its recommended working-set limit.")
                    else:
                        mps_recommended = _unknown("This PyTorch build does not expose the MPS working-set limit.")
                    allocated = getattr(mps_api, "current_allocated_memory", None)
                    if callable(allocated):
                        try:
                            amount = allocated()
                            if isinstance(amount, int) and amount >= 0:
                                mps_allocated = _known(amount, "measured")
                        except (OSError, RuntimeError, TypeError):
                            mps_allocated = _unknown("MPS allocated memory could not be queried.")
                else:
                    detail = "MPS is not available through this PyTorch runtime."
                    mps_recommended = _unknown(detail)
                    mps_allocated = _unknown(detail)
        except (AttributeError, OSError, RuntimeError, TypeError):
            mps_available = _unknown("PyTorch failed while querying MPS.")

    return NativeDeviceProbe(
        platform_name=platform_name,
        machine=machine,
        cpu_available=cpu_available,
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_available,
        cuda_available=cuda_available,
        cuda_free_bytes=cuda_free,
        cuda_total_bytes=cuda_total,
        cuda_name=cuda_name,
        cuda_compute_capability=cuda_capability,
        mps_available=mps_available,
        mps_recommended_max_bytes=mps_recommended,
        mps_allocated_bytes=mps_allocated,
        elapsed_ms=_known(0.0, "measured"),
        timed_out=False,
    )


def probe_native_device(timeout_ms: int = DEFAULT_PROBE_TIMEOUT_MS) -> NativeDeviceProbe:
    """Return local runtime facts, abandoning the caller's wait at timeout.

    A daemon thread bounds how long callers wait if a driver query stalls. The
    operating system or driver call itself cannot be forcibly cancelled, so a
    timed-out probe returns unknown values and the worker is left to finish.
    """
    started = time.monotonic()
    if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms <= 0:
        return _empty_probe(0.0, "Probe timeout must be a positive integer in milliseconds.", timed_out=False)
    result: queue.Queue[NativeDeviceProbe] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            result.put(_probe_once())
        except Exception:  # noqa: BLE001 - convert any unexpected driver/runtime failure to unknown fields.
            result.put(_empty_probe(0.0, "A runtime query failed unexpectedly.", timed_out=False))

    worker = threading.Thread(target=run, name="alter-device-probe", daemon=True)
    worker.start()
    worker.join(timeout_ms / 1000)
    elapsed_ms = (time.monotonic() - started) * 1000
    if worker.is_alive():
        return _empty_probe(elapsed_ms, "Device query exceeded the configured deadline; unavailable fields remain unknown.", timed_out=True)
    try:
        report = result.get_nowait()
    except queue.Empty:
        return _empty_probe(elapsed_ms, "Device query returned no result.", timed_out=False)
    return NativeDeviceProbe(
        platform_name=report.platform_name,
        machine=report.machine,
        cpu_available=report.cpu_available,
        ram_total_bytes=report.ram_total_bytes,
        ram_available_bytes=report.ram_available_bytes,
        cuda_available=report.cuda_available,
        cuda_free_bytes=report.cuda_free_bytes,
        cuda_total_bytes=report.cuda_total_bytes,
        cuda_name=report.cuda_name,
        cuda_compute_capability=report.cuda_compute_capability,
        mps_available=report.mps_available,
        mps_recommended_max_bytes=report.mps_recommended_max_bytes,
        mps_allocated_bytes=report.mps_allocated_bytes,
        elapsed_ms=_known(elapsed_ms, "measured"),
        timed_out=report.timed_out,
    )

