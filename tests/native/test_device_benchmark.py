from __future__ import annotations

import sys
import time

import pytest
from alter_engine import benchmark
from alter_engine.benchmark import (
    BenchmarkCache,
    BenchmarkConfig,
    clear_benchmark_cache,
    run_native_benchmark,
)
from alter_engine.device import NativeDeviceProbe, SourcedValue


def _cpu_probe(*, cuda: bool = False, mps: bool = False) -> NativeDeviceProbe:
    unknown = SourcedValue(None, "unknown", "not available in this fixture")
    return NativeDeviceProbe(
        platform_name=SourcedValue("TestOS", "reported"),
        machine=SourcedValue("TestCPU", "reported"),
        cpu_available=SourcedValue(True, "measured"),
        ram_total_bytes=unknown,
        ram_available_bytes=unknown,
        cuda_available=SourcedValue(cuda, "reported"),
        cuda_free_bytes=unknown,
        cuda_total_bytes=unknown,
        cuda_name=SourcedValue("Fixture CUDA" if cuda else None, "reported" if cuda else "unknown"),
        cuda_compute_capability=SourcedValue("9.0" if cuda else None, "reported" if cuda else "unknown"),
        mps_available=SourcedValue(mps, "reported"),
        mps_recommended_max_bytes=unknown,
        mps_allocated_bytes=unknown,
        elapsed_ms=SourcedValue(0.1, "measured"),
        timed_out=False,
    )


def test_native_benchmark_measures_fixed_workload_and_caches_by_probe() -> None:
    cache = BenchmarkCache()
    config = BenchmarkConfig(matmul_size=32, sequence_length=8, warmup_iterations=0, timed_iterations=1, max_duration_ms=10_000)
    first = run_native_benchmark(_cpu_probe(), config=config, cache=cache)

    assert first.status == "completed", first.reason
    assert first.matmul_gflops is not None and first.matmul_gflops > 0
    assert first.matmul_elapsed_ms is not None and first.matmul_elapsed_ms > 0
    assert first.forward_tokens_per_second is not None and first.forward_tokens_per_second > 0
    assert first.forward_tokens == config.sequence_length * config.timed_iterations
    assert first.elapsed_ms < config.max_duration_ms
    assert first.cached is False

    second = run_native_benchmark(_cpu_probe(), config=config, cache=cache)
    assert second.cached is True
    assert second.device_fingerprint == first.device_fingerprint
    assert second.matmul_gflops == first.matmul_gflops

    cache.clear()
    third = run_native_benchmark(_cpu_probe(), config=config, cache=cache)
    assert third.cached is False


@pytest.mark.parametrize("backend", ["cuda", "mps"])
def test_native_benchmark_rejects_gpu_backends_before_reading_device_probe(backend: str) -> None:
    class UnreadableProbe:
        def as_dict(self) -> dict[str, object]:
            raise AssertionError("GPU benchmark rejection must happen before reading a device probe.")

    result = run_native_benchmark(UnreadableProbe(), backend=backend, config=BenchmarkConfig(max_duration_ms=100))  # type: ignore[arg-type]
    assert result.status == "unavailable"
    assert result.matmul_gflops is None
    assert "CPU-only" in (result.reason or "")


@pytest.mark.parametrize("backend", ["cuda", "mps"])
def test_benchmark_worker_rejects_gpu_backends_before_importing_torch(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark.importlib, "import_module", lambda _name: pytest.fail("GPU benchmark must not initialize PyTorch."))

    result = benchmark._run_native_benchmark_workload(backend, BenchmarkConfig(), "fixture")

    assert result.status == "unavailable"
    assert "CPU-only" in (result.reason or "")


def test_bounded_worker_kills_deliberately_blocking_operation() -> None:
    timeout_seconds = 0.08
    cleanup_margin_seconds = 0.35
    started = time.perf_counter()
    outcome = benchmark._run_bounded_subprocess(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(5)"],
        input_text="",
        deadline=started + timeout_seconds,
    )
    elapsed = time.perf_counter() - started

    assert outcome.timed_out is True
    assert outcome.worker_stopped is True
    assert outcome.termination_attempted is True
    assert elapsed <= timeout_seconds + cleanup_margin_seconds


def test_native_benchmark_respects_explicit_timeout_with_bounded_cleanup() -> None:
    config = BenchmarkConfig(matmul_size=8, sequence_length=2, warmup_iterations=0, timed_iterations=1, max_duration_ms=1)
    started = time.perf_counter()
    result = run_native_benchmark(_cpu_probe(), config=config, cache=BenchmarkCache())
    elapsed = time.perf_counter() - started

    assert result.status == "timed_out"
    assert elapsed <= config.max_duration_ms / 1000 + 0.35


def test_native_benchmark_config_is_bounded() -> None:
    result = run_native_benchmark(_cpu_probe(), config=BenchmarkConfig(matmul_size=2), cache=BenchmarkCache())
    assert result.status == "unavailable"
    assert "between 8 and 512" in (result.reason or "")


def test_global_benchmark_cache_can_be_cleared() -> None:
    clear_benchmark_cache()
