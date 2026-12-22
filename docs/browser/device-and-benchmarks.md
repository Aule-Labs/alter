# Runtime device probes and browser benchmark

Alter's WebGPU benchmark measures a short workload on the adapter selected for
the current browser session. It does not grade the computer or predict how a
user model will run.

## What the benchmark runs

The default configuration is:

| Setting | Default | Allowed range |
| --- | ---: | ---: |
| Seed | 17 | Non-negative safe integer |
| Matmul size | 64 × 64 | 8–256 |
| Prefill sequence length | 16 tokens | 1–64 |
| Warmup iterations | 1 | 0–5 |
| Timed iterations | 3 | 1–20 |
| Total deadline | 1,800 ms | 1–10,000 ms |

Each timed iteration runs a deterministic F32 matmul and a tiny reference-model
prefill. The reference model has a 64-token vocabulary, 32 hidden values, one
causal attention head, a 64-value MLP, GELU activation, and a logits projection.
Its synthetic weights come from the configured seed. It does not read selected
model files, load a tokenizer, or use downloaded weights.

The benchmark dispatches both workloads to WebGPU and waits for readback before
stopping each timer. It applies the configured total deadline to setup, warmup,
matmul, and prefill. A timeout reports `timed_out`, leaves unfinished rates
unknown, and destroys Alter-owned buffers. Failed or timed-out runs are not
cached.

## Report fields

- `matmul.gflops` is measured throughput for the configured square F32 matrix.
- `forward.tokensPerSecond` counts prefill positions processed by the tiny
  synthetic model during timed iterations. It includes dispatch and readback
  synchronization time.
- `deviceFingerprint` hashes the reported adapter limits and feature names.
  It is a local cache key, not a stable hardware identity.
- `cached` indicates that the result came from the in-memory browser-session
  cache. The cache key includes the fingerprint and all benchmark settings.

The tiny prefill rate does not predict autoregressive generation, the speed of a
different architecture, or an actual tokenizer's throughput. The matmul rate
also describes only this fixed workload. Neither number is a machine score or a
cross-device ranking.

## Device facts and limits

The WebGPU probe records adapter-reported limits and features separately from
WebGPU specification defaults. It keeps unavailable fields unknown and does not
infer free VRAM from per-buffer limits. Before allocating, the benchmark checks
reported buffer and workgroup constraints for the matrix, synthetic weights,
token input, and logits output. The selected weights and total device memory do
not affect these measurements.

The browser can time out an unresolved WebGPU readback and destroy Alter-owned
buffers. A command already submitted to the GPU may finish asynchronously after
the timeout. WebGPU does not expose a general command cancellation operation.

## Verification boundary

Unit tests use a fake `GPUDeviceLike` to verify shader construction, result
fields, cache behavior, and timeout cleanup. They do not compile the shader on a
physical adapter or establish real-device performance. No physical GPU rate is
claimed by this documentation.

See [browser resource limits](resource-limits.md) and
[research limitations](../research/limitations.md) for the broader execution
boundaries.
