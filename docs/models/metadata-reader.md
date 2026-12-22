# Tier 0 metadata reader

Tier 0 reports architecture and tensor storage without loading Safetensors
payloads into memory. Local inspection reads `config.json`, an optional
`model.safetensors.index.json`, each shard's 8-byte length prefix, and each
shard's JSON header. Remote inspection is opt-in through an explicit HTTP or
HTTPS config URL. It fetches config/index JSON under the configured metadata
cap, then requires exact HTTP `206 Partial Content` responses for header
ranges. A server that ignores a Range request is rejected. Both implementations
reject redirects and embedded URL credentials, and the browser omits ambient
credentials from metadata requests.

The versioned report contains a `ModelSpec`, parameter and tensor counts,
bytes by dtype, layer count, query/KV head layout, scoped SHA-256 digests, a
support status, and warnings. Config fields come from the exact `config.json`
bytes. Tensor shapes, dtypes, and storage sizes come from validated headers.
Every shard must have contiguous, in-bounds data offsets whose lengths match
shape times dtype width. An index must account for every tensor and shard.

Digests use the following scopes:

| Scope | Bytes included |
| --- | --- |
| `config` | Complete `config.json` |
| `full` | Complete `model.safetensors.index.json` |
| `header` | Eight-byte Safetensors prefix and JSON header, excluding tensor payload |

The common limits are loaded from
`packages/shared/src/runtime-limits.v1.json`: 16 MiB per Safetensors header,
32 MiB total headers, 1 MiB config/index JSON, 256 KiB JSON control requests,
and 120,000 ms operation duration. The header/config values are the existing
browser parser defaults in `packages/webgpu/src/resource.ts`; request bytes
come from the existing MCP HTTP cap in `services/mcp/src/types.ts`; the
operation duration matches the browser and MCP defaults. The `modelMetadata`
section records the different parser ceilings: browser 64 shards and 100,000
tensors; native 128 shards and 50,000 tensors. The browser and native parsers
load their values from this contract. Each reader accepts stricter per-call
limits. Browser worker messages carry structured-clone Blob references and are
not measured as serialized JSON request bytes. The legacy standalone native
parser keeps its 2 MiB config limit and 30-minute experiment budget.

Shared v1 values are hard ceilings. A caller may request a stricter metadata
header, aggregate-header, config/index, operation, shard, or tensor-count
limit, but cannot raise the corresponding backend limits above their shared
values.

The native CLI command `alter inspect <path>` exposes Tier 0 local inspection.
It reads config, optional index, and Safetensors headers through
`inspect_model_metadata`; it does not load tensor payloads or download models.
This is separate from `alter model inspect`, which returns the execution
manifest used by native experiments.

Remote body reads stream into bounded buffers. Range replies must have the
requested byte length; the browser cancels the response stream on overflow or
any status/range/length mismatch. Native reads reapply the remaining absolute
operation deadline to each socket read so a slow-drip response cannot extend
the full request duration by resetting a per-read timeout. Both readers check
the deadline before and after report construction. Parsing, digest computation,
and report materialization are bounded by the bytes already accepted but are
not preempted mid-operation; if they finish after the deadline, the reader
returns `OPERATION_TIMEOUT`.

The default native remote-reader path runs in a child process and terminates
and reaps that process when its absolute deadline expires, covering blocking
DNS, connect, and HTTP response-header acquisition as well as body reads. A
caller-supplied opener remains an in-process testing/integration seam; its
operation deadline is cooperative and cannot forcibly cancel an arbitrary
blocking opener. The browser retains no more than the requested range length,
but Fetch may deliver one oversized stream chunk before JavaScript can inspect
it. Cancelling the stream stops subsequent delivery; it cannot preempt the
already-delivered chunk allocation.

The TypeScript entry points are `inspectModelMetadata` and
`inspectRemoteModelMetadata` from `@alter/webgpu`. Python exports
`inspect_model_metadata` and `inspect_remote_model_metadata` from
`alter_engine`. A missing `model_type` or an unknown value yields an
inspectable `familyId: "unknown"` and `supportStatus: "not-yet-supported"`.
Recognizing a family does not establish runnable execution support.
