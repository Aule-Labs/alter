# Native device probe and benchmarks

The native probe records CPU and host-memory facts exposed by the local
operating system. It does not import PyTorch or query CUDA/MPS. Native model
execution and benchmarks are CPU-only; device-wide GPU availability and free
memory are intentionally reported as unknown.

Each value carries a source: `measured`, `reported`, `default`, or `unknown`.
Unknown values are serialized as `value: null`, `source: "unknown"`, and a
detail string. The native probe does not substitute a guessed value when an
optional package, runtime API, or device query is unavailable.

## Probe fields

| Field | Source and meaning | When it is unknown |
| --- | --- | --- |
| `platform` | `platform.system()`, reported by Python. | All probe values become unknown if the worker fails or times out before returning a report. |
| `machine` | `platform.machine()`, reported by Python. | Same worker-level failures as `platform`. |
| `backends.cpu.available` | `true`, measured when the Python probe completes. | Unknown on worker-level failure or timeout. |
| `backends.cpu.ramTotalBytes` | `psutil.virtual_memory().total`, reported. | `psutil` is optional; missing `psutil`, a failed query, or an invalid value leaves this unknown. |
| `backends.cpu.ramAvailableBytes` | `psutil.virtual_memory().available`, measured at probe time. | Missing `psutil`, a failed query, or an invalid value leaves this unknown. |
| `backends.cuda.*` | Unknown. Native GPU execution is disabled by policy and the probe does not query CUDA. | Always unknown. |
| `backends.mps.*` | Unknown. Native GPU execution is disabled by policy and the probe does not query MPS. | Always unknown. |
| `elapsedMs` | Wall time for the parent probe call, measured. | It is still measured when the worker times out or returns an unusable report; an invalid timeout is rejected with a measured value of zero. |
| `timedOut` | Boolean indicating whether the worker exceeded its deadline. | This is a status flag, not a sourced value. Other worker failures and invalid responses set it to `false` and leave the probed fields unknown. |

The default timeout is 750 ms. The probe runs in a child process; on timeout the parent sends a
terminate request and then a kill if needed, with up to 100 ms for each cleanup
step. A timed-out worker returns unknown device fields rather than a partial
snapshot. A non-positive or non-integer timeout is rejected with unknown fields
and `timedOut: false`.

The probe implementation and value mappings are in
`packages/engine/src/alter_engine/device.py`. Bounded child-process cleanup is
implemented in `packages/engine/src/alter_engine/bounded_process.py`.

## Native benchmark configuration

`run_native_benchmark` accepts CPU only. A CUDA or MPS request returns an
unsupported result before PyTorch import or device probing; the benchmark does
not fall back to another backend.

| Setting | Default | Accepted range |
| --- | ---: | ---: |
| Seed | 17 | Non-negative integer |
| Matmul size | 64 × 64 | 8–512 |
| Warmup iterations | 1 | 0–5 |
| Timed iterations | 3 | 1–20 |
| Prefill sequence length | 16 tokens | 1–64 |
| Total duration budget | 1,800 ms | 1–10,000 ms |

These settings are defined by `BenchmarkConfig` in
`packages/engine/src/alter_engine/benchmark.py`. The duration budget covers
worker startup, PyTorch import, workload setup, warmup, and timed work. The
worker runs in a child process and is terminated and then killed if it exceeds
the deadline.

## The two workloads

Every warmup iteration runs one CPU matrix multiply and one tiny-model forward
pass.

**F32 matrix multiply.** Alter creates two seeded square `float32` matrices of
the configured size and measures the configured number of `torch.matmul`
iterations. `matmul.gflops` is calculated as
`2 × size³ × timedIterations / elapsedSeconds / 1,000,000,000`; the factor of
two counts one multiply and one add per matrix operation. `matmul.elapsedMs`
is the timed loop duration after synchronization.

**Tiny causal-language-model prefill.** Alter creates a seeded, synthetic
one-head model with a 64-token vocabulary, 32 hidden values, a causal attention
pass, a 64-value GELU MLP, and a vocabulary projection. It uses a batch of one
and token IDs generated locally from the configured sequence length. It reads
no model files, uses no tokenizer, and downloads no weights. `forward.tokens`
is `sequenceLength × timedIterations`; `forward.tokensPerSecond` divides that
position count by the timed forward duration. This measures fixed prefill work,
not autoregressive generation or throughput for a user's model.

## Result and evidence boundaries

`status` is `completed`, `timed_out`, or `unavailable`. The two rates have a
`measured` source when present and are unknown when the corresponding workload
did not finish. `elapsedMs` is the total call duration. A non-cached completed
result measures the requested backend during this session. A completed result
may be cached in process memory using a fingerprint of stable probe fields,
backend, and all benchmark settings; a cache hit repeats that session's prior
measurement. The fingerprint is a cache key, not a stable hardware identity.
The cache is not persisted or sent over a network. Timed-out and unavailable
results are not cached. A timeout after the matrix workload can retain its
measured matrix result while leaving forward fields unknown.

The reported rates describe only these fixed CPU workloads. They are not a
machine score, model-fit verdict, or prediction of model performance. The
native tests exercise the CPU probe and benchmark, plus explicit early
rejection of GPU requests. Browser WebGPU has a separate Dense-only path and a
512 MiB Alter-owned allocation cap; it cannot report total device free memory.
