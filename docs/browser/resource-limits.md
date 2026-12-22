# Browser resource limits

The browser applies separate caps to selected file size, metadata parsing, executable parameters, host memory estimates, GPU buffers, and work.

| Resource | Default limit | Behavior |
| --- | ---: | --- |
| Combined selected model bytes | 3,000,000,000 bytes | Blocks execution above the cap; config and Safetensors-header-only inspection can proceed under their independent metadata caps. |
| Safetensors headers | 16 MiB per file and 32 MiB combined | Reads each 8-byte prefix first and rejects oversize headers before reading header JSON. |
| Config JSON metadata | 1 MiB | Bounds the config bytes parsed by the metadata reader. |
| Safetensors shards | 64 files | Rejects larger selections before reading prefixes. |
| Safetensors tensors | 100,000 entries combined | Rejects larger tensor sets before descriptor expansion for each header. |
| Dense execution weight and bias tensors | 32 MiB | Larger or unsupported tensor sets remain inspection-only or are rejected for execution. |
| Estimated browser CPU memory | 1 GiB | Used as a guard estimate; it is not a promise about actual available memory. |
| Alter-owned GPU allocations | 512 MiB | Allocation tracker rejects requests above the budget and releases buffers after each pass. |
| Evaluation examples / batch | 8 / 1 | Keeps browser evaluations bounded. |
| Context length | 128 | Default profile ceiling. |
| Component scan candidates | 8 | Default profile ceiling. |
| Forward passes | 16 | Default profile ceiling. |
| Concurrent experiments | 1 | A second run is rejected while one is active. |
| WebGPU runtime benchmark | 1,800 ms default; 10,000 ms maximum | Covers setup, warmup, matmul, and tiny reference-model prefill. |
| Operation duration | 120 seconds | Worker work and remote I/O are cancelled on timeout; bounded report finalization is checked before and after it. |

Memory estimates account conservatively for weight copies and activation storage, but browsers cannot report all available RAM or VRAM and drivers may allocate opaque internal buffers. The 3 GB cap blocks execution; metadata-only inspection can still read config and headers within their separate caps. CPU/GPU estimates are separate safeguards, not guarantees that a device can execute every file below the cap.

WebGPU reports per-resource limits such as maximum buffer sizes; it does not
report total free GPU memory. A runtime verdict that depends on cumulative
available VRAM must remain `unknown_device` unless a separate source supplies
that total. The 512 MiB allocation tracker is an Alter-owned application
guard for buffers Alter requests, not a measurement of device capacity.

Cancellation stops worker-side loops and releases Alter-owned resources. Already submitted GPU commands may finish before the browser releases their resources.

Metadata deadline checks also cover config/header parsing, hashing, and report
construction. These bounded finalization steps cannot be preempted while a
Web Crypto digest or synchronous parser is running; if they finish after the
deadline, inspection returns `OPERATION_TIMEOUT`.

For HTTP ranges, the application retains at most the exact requested byte
count and cancels the stream as soon as a larger chunk arrives. Fetch can hand
JavaScript one oversized stream chunk before the reader can inspect its size;
cancellation stops later delivery but cannot undo that chunk's allocation.

The per-header, aggregate-header, config JSON, JSON control-request, and
operation limits come from the versioned shared file
`packages/shared/src/runtime-limits.v1.json`. Its `modelMetadata.browser`
entry records the browser's 64-shard and 100,000-tensor parser ceilings;
`modelMetadata.native` records the separate native 128-shard and 50,000-tensor
ceilings. Browser worker messages are structured-clone messages containing
`Blob` references; the JSON control request cap does not apply to their tensor
payloads. Each reader accepts a lower per-operation cap and enforces its own
default. Shared v1 parsing and duration limits are hard ceilings; callers can
lower them for a stricter operation but cannot raise them through
metadata-reader options.

Workbench resource and benchmark values must name their source. Adapter limits
are reported by WebGPU, benchmark throughput is measured for the current
session, and values that cannot be obtained remain unknown. A benchmark result
describes its fixed workload; it is not a computer score or a prediction of
model token speed. The browser's fixed 64×64 F32 matmul reports measured
GFLOP/s for that session. The native runner's tiny reference-LM prefill
reports tokens/s for that fixed prefill workload, not for another model.
The runtime benchmark reports fixed-workload matmul and tiny prefill throughput.
See [device probes and benchmarks](device-and-benchmarks.md) for its exact
workload and interpretation limits.
