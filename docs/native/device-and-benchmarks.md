# Native device probe and benchmarks

The native probe records facts exposed by the local operating system and
PyTorch. It does not decide whether a model fits, establish model compatibility,
or guarantee that a later allocation will succeed. Memory availability may
change immediately after the probe.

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
| `backends.cuda.available` | `torch.cuda.is_available()`, reported. | Unknown if PyTorch is absent, the API is missing, or the CUDA query raises an error. |
| `backends.cuda.freeBytes` | First value from `torch.cuda.mem_get_info()`, measured. | Unknown if CUDA is unavailable or PyTorch cannot query free memory. |
| `backends.cuda.totalBytes` | Second value from `torch.cuda.mem_get_info()`, reported. | Unknown if CUDA is unavailable or PyTorch cannot query total memory. |
| `backends.cuda.name` | `name` from `torch.cuda.get_device_properties(0)`, reported. | Unknown if CUDA is unavailable or the property query does not provide a name. |
| `backends.cuda.computeCapability` | The major and minor values from `torch.cuda.get_device_properties(0)`, reported as a string such as `9.0`. | Unknown if CUDA is unavailable or the properties do not contain both integer values. |
| `backends.mps.available` | `torch.backends.mps.is_available()`, reported. | Unknown if PyTorch is absent, the API is missing, or the MPS query raises an error. |
| `backends.mps.recommendedMaxBytes` | `torch.mps.recommended_max_memory()`, reported. This is a recommended working-set ceiling, not free memory. | Unknown if MPS is unavailable, the method is absent, or it cannot return a positive integer. |
| `backends.mps.allocatedBytes` | `torch.mps.current_allocated_memory()`, measured at probe time. | Unknown if MPS is unavailable, the method is absent, or it cannot return a non-negative integer. |
| `elapsedMs` | Wall time for the parent probe call, measured. | It is still measured when the worker times out or returns an unusable report; an invalid timeout is rejected with a measured value of zero. |
| `timedOut` | Boolean indicating whether the worker exceeded its deadline. | This is a status flag, not a sourced value. Other worker failures and invalid responses set it to `false` and leave the probed fields unknown. |

The default timeout is 750 ms. The deadline includes subprocess startup and
PyTorch import. The probe runs in a child process; on timeout the parent sends a
terminate request and then a kill if needed, with up to 100 ms for each cleanup
step. A timed-out worker returns unknown device fields rather than a partial
snapshot. A non-positive or non-integer timeout is rejected with unknown fields
and `timedOut: false`.

The probe implementation and value mappings are in
`packages/engine/src/alter_engine/device.py`. Bounded child-process cleanup is
implemented in `packages/engine/src/alter_engine/bounded_process.py`.

## Native benchmark configuration

`run_native_benchmark` accepts `cpu`, `cuda`, or `mps`; it defaults to `cpu`.
It runs only when the probe reports the requested backend as available. An
unavailable backend returns an `unavailable` result; the benchmark does not
fall back to a different backend.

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

Every warmup iteration runs one matrix multiply and one tiny-model forward pass.
The implementation synchronizes CUDA or MPS after warmup and after each timed
workload so asynchronous device work is included in the measured intervals.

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

The reported rates describe only these fixed workloads. They are not a machine
score, cross-device ranking, model-fit verdict, or prediction of model
performance. The native tests exercise the probe with controlled dependency
fixtures and exercise the benchmark on CPU, including timeout and cache cases.
They do not establish CUDA or MPS throughput. No physical GPU throughput claim
is made here.
