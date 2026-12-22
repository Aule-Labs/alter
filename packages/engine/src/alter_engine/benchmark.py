"""Short, deterministic native microbenchmarks for the current session.

The tiny reference model is initialized from a fixed seed in code. No model
weights or tokenizer are downloaded, read from disk, or written to the repo.
Its token rate is a small prefill workload, not a prediction for another model.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from .bounded_process import run_bounded_subprocess as _run_bounded_subprocess
from .device import NativeDeviceProbe

BenchmarkStatus = Literal["completed", "timed_out", "unavailable"]
BENCHMARK_SCHEMA_VERSION = "1.0"
_WORKER_SCRIPT = "from alter_engine.benchmark import _benchmark_subprocess_entry; _benchmark_subprocess_entry()"


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 17
    matmul_size: int = 64
    warmup_iterations: int = 1
    timed_iterations: int = 3
    sequence_length: int = 16
    max_duration_ms: int = 1_800

    def validate(self) -> str | None:
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            return "Benchmark seed must be a non-negative integer."
        if not isinstance(self.matmul_size, int) or isinstance(self.matmul_size, bool) or not 8 <= self.matmul_size <= 512:
            return "Matmul size must be between 8 and 512."
        if not isinstance(self.warmup_iterations, int) or isinstance(self.warmup_iterations, bool) or not 0 <= self.warmup_iterations <= 5:
            return "Warmup iterations must be between 0 and 5."
        if not isinstance(self.timed_iterations, int) or isinstance(self.timed_iterations, bool) or not 1 <= self.timed_iterations <= 20:
            return "Timed iterations must be between 1 and 20."
        if not isinstance(self.sequence_length, int) or isinstance(self.sequence_length, bool) or not 1 <= self.sequence_length <= 64:
            return "Sequence length must be between 1 and 64."
        if not isinstance(self.max_duration_ms, int) or isinstance(self.max_duration_ms, bool) or not 1 <= self.max_duration_ms <= 10_000:
            return "Benchmark duration must be between 1 and 10,000 milliseconds."
        return None


@dataclass(frozen=True)
class NativeBenchmarkResult:
    status: BenchmarkStatus
    backend: str
    device_fingerprint: str | None
    config: BenchmarkConfig
    matmul_gflops: float | None
    matmul_elapsed_ms: float | None
    matmul_iterations: int
    forward_tokens_per_second: float | None
    forward_elapsed_ms: float | None
    forward_tokens: int
    elapsed_ms: float
    cached: bool
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        def measured(item: float | None) -> dict[str, Any]:
            return {"value": item, "source": "measured" if item is not None else "unknown"}

        return {
            "schemaVersion": BENCHMARK_SCHEMA_VERSION,
            "status": self.status,
            "backend": self.backend,
            "deviceFingerprint": self.device_fingerprint,
            "config": asdict(self.config),
            "matmul": {
                "gflops": measured(self.matmul_gflops),
                "elapsedMs": measured(self.matmul_elapsed_ms),
                "iterations": self.matmul_iterations,
            },
            "forward": {
                "tokensPerSecond": measured(self.forward_tokens_per_second),
                "elapsedMs": measured(self.forward_elapsed_ms),
                "tokens": self.forward_tokens,
                "workload": "fixed-seed tiny reference LM prefill",
            },
            "elapsedMs": measured(self.elapsed_ms),
            "cached": self.cached,
            "reason": self.reason,
            "notes": [
                "Rates describe this fixed benchmark workload on the requested backend.",
                "Tiny reference LM tokens per second measure prefill only; they do not predict another model's generation rate.",
                "No numeric result is a machine grade or cross-device ranking.",
            ],
        }


class BenchmarkCache:
    """In-memory-only cache. Results are not persisted or sent over a network."""

    def __init__(self) -> None:
        self._items: dict[str, NativeBenchmarkResult] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> NativeBenchmarkResult | None:
        with self._lock:
            return self._items.get(key)

    def put(self, key: str, result: NativeBenchmarkResult) -> None:
        with self._lock:
            self._items[key] = result

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_SESSION_CACHE = BenchmarkCache()


def clear_benchmark_cache() -> None:
    """Forget all process-local benchmark results."""
    _SESSION_CACHE.clear()


def _value_dict(item: Any) -> Any:
    if isinstance(item, dict):
        return item
    if hasattr(item, "as_dict"):
        return item.as_dict()
    return {"value": None, "source": "unknown"}


def device_fingerprint(probe: NativeDeviceProbe, backend: str) -> str:
    """Hash stable probe fields; omit changing free and allocated memory."""
    data = probe.as_dict()
    selected = data.get("backends", {}).get(backend, {})
    if backend == "cuda":
        stable = {"platform": _value_dict(data.get("platform")), "machine": _value_dict(data.get("machine")), "backend": backend,
                  "name": _value_dict(selected.get("name")), "computeCapability": _value_dict(selected.get("computeCapability")),
                  "totalBytes": _value_dict(selected.get("totalBytes"))}
    elif backend == "mps":
        stable = {"platform": _value_dict(data.get("platform")), "machine": _value_dict(data.get("machine")), "backend": backend,
                  "recommendedMaxBytes": _value_dict(selected.get("recommendedMaxBytes"))}
    else:
        stable = {"platform": _value_dict(data.get("platform")), "machine": _value_dict(data.get("machine")), "backend": backend}
    payload = json.dumps(stable, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class _TinyReferenceLM:
    """A tiny one-head causal LM used only to measure a fixed local workload."""

    def __new__(cls, torch: Any) -> Any:
        nn = torch.nn

        class TinyReferenceLMModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embedding = nn.Embedding(64, 32)
                self.query = nn.Linear(32, 32, bias=False)
                self.key = nn.Linear(32, 32, bias=False)
                self.value = nn.Linear(32, 32, bias=False)
                self.attn_out = nn.Linear(32, 32, bias=False)
                self.mlp_up = nn.Linear(32, 64)
                self.mlp_down = nn.Linear(64, 32)
                self.lm_head = nn.Linear(32, 64, bias=False)

            def forward(self, tokens: Any) -> Any:
                hidden = self.embedding(tokens)
                query = self.query(hidden)
                key = self.key(hidden)
                value = self.value(hidden)
                scores = torch.matmul(query, key.transpose(-1, -2)) / (32 ** 0.5)
                seq = tokens.shape[-1]
                causal = torch.triu(torch.ones((seq, seq), dtype=torch.bool, device=tokens.device), diagonal=1)
                scores = scores.masked_fill(causal, float("-inf"))
                attention = torch.matmul(torch.softmax(scores, dim=-1), value)
                hidden = hidden + self.attn_out(attention)
                hidden = hidden + self.mlp_down(torch.nn.functional.gelu(self.mlp_up(hidden)))
                return self.lm_head(hidden)

        return TinyReferenceLMModule()


def _sync(torch: Any, backend: str) -> None:
    if backend == "cuda":
        torch.cuda.synchronize()
    elif backend == "mps":
        torch.mps.synchronize()


def _result(
    status: BenchmarkStatus,
    backend: str,
    fingerprint: str | None,
    config: BenchmarkConfig,
    elapsed_ms: float,
    reason: str,
) -> NativeBenchmarkResult:
    return NativeBenchmarkResult(status, backend, fingerprint, config, None, None, 0, None, None, 0, elapsed_ms, False, reason)


def _run_native_benchmark_workload(
    backend: Literal["cpu", "cuda", "mps"],
    config: BenchmarkConfig,
    fingerprint: str,
) -> NativeBenchmarkResult:
    """Run torch work in the child process so the parent can enforce a deadline."""
    started = time.perf_counter()
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError):
        return _result("unavailable", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "PyTorch is unavailable for the native benchmark.")
    deadline = started + config.max_duration_ms / 1000
    if time.perf_counter() >= deadline:
        return _result("timed_out", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "Native benchmark exceeded its time budget during runtime initialization.")

    try:
        torch.manual_seed(config.seed)
        device = torch.device(backend)
        model = _TinyReferenceLM(torch).to(device).eval()
        tokens = torch.arange(config.sequence_length, dtype=torch.long).remainder(64).unsqueeze(0).to(device)
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        left = torch.randn((config.matmul_size, config.matmul_size), generator=generator, dtype=torch.float32).to(device)
        right = torch.randn((config.matmul_size, config.matmul_size), generator=generator, dtype=torch.float32).to(device)
    except (RuntimeError, TypeError, ValueError) as error:
        return _result("unavailable", backend, fingerprint, config, (time.perf_counter() - started) * 1000, f"Could not prepare the fixed benchmark on {backend}: {type(error).__name__}.")

    def timed_out() -> bool:
        return time.perf_counter() >= deadline

    try:
        for _ in range(config.warmup_iterations):
            if timed_out():
                return _result("timed_out", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "Native benchmark exceeded its time budget during warmup.")
            torch.matmul(left, right)
            with torch.no_grad():
                model(tokens)
        _sync(torch, backend)
        if timed_out():
            return _result("timed_out", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "Native benchmark exceeded its time budget after warmup.")

        matmul_started = time.perf_counter()
        for _ in range(config.timed_iterations):
            if timed_out():
                return _result("timed_out", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "Native benchmark exceeded its time budget during matmul.")
            torch.matmul(left, right)
        _sync(torch, backend)
        matmul_elapsed = time.perf_counter() - matmul_started
        matmul_ops = 2 * config.matmul_size**3 * config.timed_iterations
        gflops = matmul_ops / max(matmul_elapsed, 1e-9) / 1e9
        if timed_out():
            partial = _result("timed_out", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "Matmul completed, but the tiny-model forward benchmark exceeded its time budget.")
            return replace(partial, matmul_gflops=gflops, matmul_elapsed_ms=matmul_elapsed * 1000, matmul_iterations=config.timed_iterations)

        forward_started = time.perf_counter()
        for _ in range(config.timed_iterations):
            if timed_out():
                partial = _result("timed_out", backend, fingerprint, config, (time.perf_counter() - started) * 1000, "Native benchmark exceeded its time budget during forward passes.")
                return replace(partial, matmul_gflops=gflops, matmul_elapsed_ms=matmul_elapsed * 1000, matmul_iterations=config.timed_iterations)
            with torch.no_grad():
                model(tokens)
        _sync(torch, backend)
        forward_elapsed = time.perf_counter() - forward_started
        forward_tokens = config.sequence_length * config.timed_iterations
        tokens_per_second = forward_tokens / max(forward_elapsed, 1e-9)
    except (RuntimeError, OSError, TypeError, ValueError) as error:
        return _result("unavailable", backend, fingerprint, config, (time.perf_counter() - started) * 1000, f"The {backend} benchmark workload failed: {type(error).__name__}.")

    return NativeBenchmarkResult(
        status="completed",
        backend=backend,
        device_fingerprint=fingerprint,
        config=config,
        matmul_gflops=gflops,
        matmul_elapsed_ms=matmul_elapsed * 1000,
        matmul_iterations=config.timed_iterations,
        forward_tokens_per_second=tokens_per_second,
        forward_elapsed_ms=forward_elapsed * 1000,
        forward_tokens=forward_tokens,
        elapsed_ms=(time.perf_counter() - started) * 1000,
        cached=False,
    )


def _benchmark_subprocess_entry() -> None:
    """Read one local benchmark request from stdin and print its JSON result."""
    try:
        request = json.load(sys.stdin)
        config = BenchmarkConfig(**request["config"])
        result = _run_native_benchmark_workload(request["backend"], config, request["fingerprint"])
        response = {"result": asdict(result)}
    except Exception as error:  # noqa: BLE001 - return a bounded failure record to the parent.
        response = {"error": f"Benchmark worker failed: {type(error).__name__}."}
    sys.stdout.write(json.dumps(response, allow_nan=False) + "\n")


def _decode_worker_result(stdout: str) -> NativeBenchmarkResult | None:
    for line in reversed(stdout.splitlines()):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        result = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            continue
        config_data = result.get("config")
        if not isinstance(config_data, dict):
            return None
        try:
            return NativeBenchmarkResult(**{**result, "config": BenchmarkConfig(**config_data)})
        except (TypeError, ValueError):
            return None
    return None


def run_native_benchmark(
    probe: NativeDeviceProbe,
    *,
    backend: Literal["cpu", "cuda", "mps"] = "cpu",
    config: BenchmarkConfig = BenchmarkConfig(),
    cache: BenchmarkCache = _SESSION_CACHE,
) -> NativeBenchmarkResult:
    """Measure a fixed native workload with a killable wall-clock deadline."""
    started = time.perf_counter()
    invalid = config.validate()
    if invalid:
        return _result("unavailable", backend, None, config, (time.perf_counter() - started) * 1000, invalid)
    report = probe.as_dict()
    available = report.get("backends", {}).get(backend, {}).get("available", {}).get("value")
    fingerprint = device_fingerprint(probe, backend)
    if available is not True:
        reason = f"The {backend} backend is not reported available by the native device probe."
        return _result("unavailable", backend, fingerprint, config, (time.perf_counter() - started) * 1000, reason)
    cache_key = f"{fingerprint}:{json.dumps(asdict(config), sort_keys=True, separators=(',', ':'))}"
    cached = cache.get(cache_key)
    if cached is not None:
        return replace(cached, cached=True)

    deadline = started + config.max_duration_ms / 1000
    request = json.dumps({"backend": backend, "config": asdict(config), "fingerprint": fingerprint}, separators=(",", ":"))
    outcome = _run_bounded_subprocess([sys.executable, "-c", _WORKER_SCRIPT], input_text=request, deadline=deadline)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if outcome.timed_out:
        if not outcome.termination_attempted:
            reason = "Native benchmark exceeded its wall-clock budget; the worker completed after the deadline."
        elif outcome.worker_stopped:
            reason = "Native benchmark exceeded its wall-clock budget; terminate was requested and kill was sent if needed, and the worker exited within the cleanup budget."
        else:
            reason = "Native benchmark exceeded its wall-clock budget; the worker was sent terminate and kill but did not exit within the cleanup budget."
        return _result("timed_out", backend, fingerprint, config, elapsed_ms, reason)
    if outcome.error is not None:
        return _result("unavailable", backend, fingerprint, config, elapsed_ms, outcome.error)
    if outcome.return_code != 0 or outcome.stdout is None:
        return _result("unavailable", backend, fingerprint, config, elapsed_ms, "Benchmark worker exited without a usable result.")
    result = _decode_worker_result(outcome.stdout)
    if result is None:
        return _result("unavailable", backend, fingerprint, config, elapsed_ms, "Benchmark worker returned an invalid result.")
    result = replace(result, elapsed_ms=elapsed_ms, cached=False)
    if result.status == "completed":
        cache.put(cache_key, result)
    return result

