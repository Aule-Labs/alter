# Alter security review handoff

**Date:** 2026-12-18 UTC<br>
**Agent:** `/root/alter_security_final`<br>
**Role:** Independent security review<br>
**Requested model:** `gpt-6-luna`<br>
**Requested reasoning:** `max` (highest Luna level listed by the runtime; `xhigh` is not listed)<br>
**Effective model/reasoning:** Not exposed by the runtime<br>
**Scope:** Native model files and artifacts, browser file parsing/resource controls, MCP authentication/session/bridge boundaries, deployment settings<br>
**Status:** Review complete; no high-severity issue found. No product source was changed.

## Reviewed controls

- Native Safetensors directories validate config/index sizes, reject duplicate JSON keys, cap each header at 16 MiB and aggregate headers at 32 MiB, cap shards at 128 and tensors at 50,000, validate tensor shapes/offsets, reject path escape through indexed shards, and compare file size/header length again after preflight. Native model execution uses `local_files_only=True` and `trust_remote_code=False`. See `packages/engine/src/alter_engine/safetensors.py` and `packages/engine/src/alter_engine/experiments.py`.
- Browser selection checks the combined 3,000,000,000-byte limit before reading the optional config or Safetensors headers. Header reads use an 8-byte prefix first, then enforce 16 MiB per file / 32 MiB combined; it caps selected shards at 64 and tensors at 100,000. Dense execution is restricted to an explicit `alter-dense-safetensors-v1` mapping, F32 weights/biases, 2–8 layers, dimensions up to 4,096, and 32 MiB mapped parameters. GPU buffers are accounted against a 512 MiB Alter-owned allocation budget, one experiment runs at a time, and worker operations have a 120-second deadline. This does not account for all browser/driver allocations.
- MCP API keys and bridge tokens are compared using SHA-256 digests with `timingSafeEqual`; bridge tokens are random 32-byte values. User sessions are bound to principal IDs, bridge operations require the scoped session token, and model IDs are opaque. Request bodies are capped at 256 KiB, metadata/results at 1 MiB, sessions/models/queues/jobs have configured caps, and model paths are not sent to the service.
- The bridge requires HTTPS for non-loopback service URLs, sends credentials in bearer headers rather than command-line arguments, starts Python with an argument array (no shell), caps captured stdout at 1 MiB and retained stderr at 64 KiB, bounds progress lines, applies operation timeouts, requests cancellation, waits for child close with a kill escalation, and cleans temporary job files afterward.
- `render.yaml` declares `autoDeployTrigger: off`, injects the API key as an unsynchronized secret, and uses `/ready` as the readiness check. Render deployment remains deferred.

## Residual findings

1. **Low — bounded config/index reads have a local TOCTOU gap.** `packages/engine/src/alter_engine/safetensors.py:111-124` calls `stat()` to enforce the 2 MiB limit and then calls unbounded `Path.read_bytes()`. If a config or index file grows between those calls, the read can exceed the intended allocation limit. This requires a concurrent writer to the user-selected local model directory; ordinary static oversized files are rejected. A follow-up can open once, use `fstat`, and read at most `max_bytes + 1` bytes, with a regression that simulates growth/replacement.

2. **Low — browser JSON parsing accepts duplicate object keys.** `packages/webgpu/src/safetensors.ts:86` uses `JSON.parse` for Safetensors headers, which resolves duplicate property names using the last value; the native parser rejects duplicate keys in `packages/engine/src/alter_engine/safetensors.py:102-108`. This does not execute code, and the browser still validates the selected final descriptor and its byte ranges, but malformed-file behavior differs across the browser/native parsers. Consider a duplicate-aware header parser and regression fixture for parity.

3. **Operational hardening — no application-level HTTP request rate limiter was found.** `services/mcp/src/http.ts:254-258` creates the HTTP server without per-principal/IP rate limiting or explicit server timeout configuration. `services/mcp/src/types.ts:32-48` bounds sessions, queued/running jobs, request/result sizes, and model budgets, but those do not cap the frequency of authenticated low-cost requests. This is not an unauthenticated access path, and the service has not been deployed. Before exposing MCP to broad or shared use, add a gateway/application rate limit and tests; avoid describing the current quotas as request-rate limits.

These are defense-in-depth recommendations for local concurrent file mutation and authenticated remote abuse. The reviewed implementation did not show path traversal into the local filesystem, remote-code model loading, credential logging, bridge shell injection, cross-principal session access, or an unbounded bridge process-output capture.

## Verification

Executed against the current tree:

- `npm test --workspace @alter/mcp` — 12 passed, including authentication/session scope, model-path disclosure rejection, queue/cancellation, aggregate concurrency, expiration, bridge cleanup, and resource-budget tests.
- `npm test --workspace @alter/webgpu` — 21 passed across parser preflight/size limits, worker execution, numeric parity, cancellation, and download helper behavior.
- `py -3 -m pytest -q tests/native/test_safetensors.py` — 24 passed, including invalid headers, duplicate keys, malformed paths/indices, aggregate header/shard/tensor limits, offset validation, and statistics.
- Parent orchestrator independently recorded the full integrated result: `npm test` 42/42 and native pytest 35/35.
- This is a source review and targeted test pass, not a penetration test or verification of browser file-picker/download UI. The user stopped Computer Use, so selected-file browser UI was not manually exercised.

## Next step

The orchestrator should decide whether to address the two low findings before the first private source push. At minimum, record request-rate limiting as future hardening before any broad hosted MCP deployment. Do not mark the manual browser picker/export flow as verified.
