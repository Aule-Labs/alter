# Runtime admission-limit audit

Audit date: 2026-12-21. This inventory compares fixed admission and resource
limits in the browser packages, native engine/CLI, MCP service and the static
web documentation. It describes the current source values; a caller may lower
the native/MCP budgets, while MCP also rejects values above its server defaults.

Classification: **safety** limits bound parsing, memory, time, concurrency or
payload work; **spec** limits define an accepted file/config shape; **product**
limits bound a user-facing workload or result list. The browser and native
Safetensors caps intentionally differ because they are different backends.

## Browser and static workbench

| Limit | Source of truth | Public/static documentation | Type and audit result |
| --- | --- | --- | --- |
| Combined selected files: 3,000,000,000 bytes, including config | `packages/webgpu/src/resource.ts:3`; enforced in `packages/webgpu/src/safetensors.ts:204-229` | `docs/browser/resource-limits.md:7`; `apps/web/llms-content.md:84`; `apps/web/public/dense-safetensors-v1.md:9`; Workbench label at `apps/web/src/pages/Workbench.tsx:491` | Safety; agrees. The Workbench rounds this to 3.00 GB. |
| `config.json`: 1 MiB | `packages/webgpu/src/resource.ts:4`; `packages/webgpu/src/safetensors.ts:187-220` | `apps/web/public/dense-safetensors-v1.md:8` | Safety; agrees. The shorter browser resource table omits this detail. |
| Safetensors header: 16 MiB per shard, 32 MiB combined; 64 shards; 100,000 tensor descriptors combined | `packages/webgpu/src/resource.ts:5-8`; preflight and aggregate checks in `packages/webgpu/src/safetensors.ts:48-115, 204-240` | `docs/browser/resource-limits.md:8-10`; `apps/web/llms-content.md:85-86`; `apps/web/public/dense-safetensors-v1.md:10` | Safety; agrees. Browser checks the 8-byte length prefix before reading header JSON. |
| Browser tensor dimension ≤ 2,147,483,647; products/byte lengths must also fit `Number.MAX_SAFE_INTEGER` | `packages/webgpu/src/resource.ts:9, 38-60` | Not stated numerically | Safety; source-only arithmetic guard. This is not the Dense v1 execution dimension (see below). |
| Dense v1 layers: 2–8; each dimension: 1–4,096; mapped F32 weights and biases ≤ 32 MiB | `packages/webgpu/src/dense-safetensors.ts:5-8, 60-64, 132-140, 161-177` | `docs/browser/resource-limits.md:11`; `docs/browser/workbench.md:7`; `apps/web/llms-content.md:87`; `apps/web/public/dense-safetensors-v1.md:12-15`; Workbench label at `apps/web/src/pages/Workbench.tsx:492` | Spec/safety; agrees. The parser's generic maximum dimension is broader than the executable Dense v1 dimension. |
| Dense config identifiers: model ID at most 128 characters; display name 1–128 characters | `packages/webgpu/src/dense-safetensors.ts:125-129` | Not stated | Spec; source-only. |
| Default browser profile: 1 GiB estimated CPU; 512 MiB tracked Alter GPU buffers; 128 context tokens; batch 1; 8 candidates; 8 examples; 16 forwards; 120 seconds; one active experiment | `packages/webgpu/src/resource.ts:25-36`; runtime enforcement in `packages/webgpu/src/webgpu.ts:267-273, 370-379` and `packages/webgpu/src/worker/analysis.worker.ts:117-136` | `docs/browser/resource-limits.md:12-19`; `apps/web/llms-content.md:88-91`; Dense guide deadline/GPU caveat at `apps/web/public/dense-safetensors-v1.md:17`; Workbench shows GPU and batch at `apps/web/src/pages/Workbench.tsx:493-494` | Safety/product; agrees. Workbench intentionally surfaces only four concise labels. CPU/GPU values are estimates/accounting bounds, not a guarantee of device capacity. |
| Browser memory estimate: weights ×2, activations and attention temporaries, plus `max(64 MiB, 25% of model bytes)` | `packages/webgpu/src/resource.ts:80-110` | `docs/browser/resource-limits.md:21-23`; `docs/research/limitations.md:11` | Safety/accounting; docs state the estimate is not a device-memory guarantee. |
| Actual WebGPU per-buffer, storage-binding and workgroup limits come from the requested adapter/device; workgroup fallback is 65,535 only if the runtime field is absent | `packages/webgpu/src/webgpu.ts:80-89, 267-273, 288-290` | `apps/web/public/dense-safetensors-v1.md:17` describes adapter variability; `apps/web/llms-content.md:93-96` | Runtime-defined; no fixed cross-device value to publish. |
| Tensor-statistics request: at most 32,768 sample values; sample reads use ≤256 KiB windows and at most 128 windows | `packages/webgpu/src/worker/protocol.ts:60-61`; UI request at `apps/web/src/pages/Workbench.tsx:326`; sampler in `packages/webgpu/src/safetensors.ts:337-357` | Not listed in the resource guide | Product/safety; source-only implementation detail. |
| Imported artifact ≤1 MiB; local artifact history retains 12 entries | `apps/web/src/pages/Workbench.tsx:29-31, 411-423` | Not listed in browser resource docs | Safety/product; source-only UI bounds. |

The static bundle does not own a second inference backend. The landing page,
Workbench labels and LLM guide are built from `apps/web`; `apps/web/public/llms.txt`
is generated from `apps/web/llms-content.md` by
`apps/web/scripts/generate-llms.mjs:5-8, 30-34`. The deployed personal-site
repository is separate from this source checkout, so this audit only verifies
the source bundle and generated guide, not a new deployment.

## Native parser, engine and CLI

| Limit | Source of truth | Documentation | Type and audit result |
| --- | --- | --- | --- |
| Safetensors header 16 MiB per file and 32 MiB total; 128 shards; 50,000 tensors; config/index JSON 2 MiB; dimension and byte-length arithmetic ≤2^63−1 | `packages/engine/src/alter_engine/safetensors.py:20-25, 177-207, 221-223, 262-272, 319-338` | `docs/architecture/engine.md:9`; native security handoff `docs/execution/handoffs/alter-security-final.md:14` | Safety; header/shard/tensor values agree. The 2 MiB config/index and dimension bounds are not in the current architecture summary. |
| Default run budget: model 10 GiB, estimated CPU 32 GiB, GPU 0 (CUDA requires positive explicit budget), context 1,024, batch 1, 32 candidates, 128 examples, 256 forwards, 30 minutes, one concurrent experiment | `packages/engine/src/alter_engine/experiments.py:23-34, 398-403, 440-447` | `docs/architecture/engine.md:52-64`; CLI default model cap at `docs/cli/commands.md:32` | Safety/product; agrees. Budget values are overridable by CLI request flags. Estimated CPU is 3× file bytes, not measured resident memory. |
| Run captures: at most min(16, candidate budget); captured activation values at most min(1,000,000, CPU budget / 4) elements | `packages/engine/src/alter_engine/experiments.py:425-427, 700-702` | Not listed in the main engine resource table | Safety; source-only secondary bounds. |
| Evaluation JSON input ≤4 MiB | `packages/engine/src/alter_engine/cli.py:262, 278-289` | Not listed in `docs/cli/commands.md` | Safety; undocumented input bound. |
| Dataset JSONL ≤16 MiB total, each line ≤1 MiB, rows bounded by `--max-examples` (default 128) | `packages/engine/src/alter_engine/cli.py:455-483, 491-496, 825-834` | Dataset behavior described at `docs/cli/commands.md` but the byte/line bounds are omitted | Safety; undocumented byte bounds. |
| Tensor listing defaults to 200 and accepts 1–10,000; statistics default to 1,000,000 sampled elements | `packages/engine/src/alter_engine/cli.py:734-751`; enforcement at `packages/engine/src/alter_engine/safetensors.py:469-480, 511-523` | `docs/cli/commands.md:32` | Product/safety; defaults agree; maximum listing count is omitted. Native `max-elements` is positive and caller-configurable; 1,000,000 is a default, not a hard upper cap. |
| Statistics read chunk defaults to 4 MiB and is capped at 64 MiB by the sampler | `packages/engine/src/alter_engine/safetensors.py:511-535` | Not listed | Safety; direct engine API detail. The exposed CLI does not set this parameter. |
| Scan CLI defaults to 16 candidates; its `max-components` input is positive, with the engine resource budget default at 32 candidates | `packages/engine/src/alter_engine/cli.py:836-852`; `packages/engine/src/alter_engine/experiments.py:23-34, 590-627` | `docs/cli/commands.md` example uses 8; architecture table states 32 | Product; docs describe a valid example and max budget but not CLI's 16 default. |

Native user-supplied budget flags are not all clamped to a fixed global maximum;
their defaults are admission limits, and accepted overrides still face parser,
model and operation checks. Do not describe the defaults as immutable hard
ceilings.

## MCP service and local bridge

| Limit | Source of truth | Documentation | Type and audit result |
| --- | --- | --- | --- |
| 32 active sessions total, 8 per principal, 4 models/session, 4 created drafts/session, 4 pending jobs/session, 1 running/session, 4 running total, 128 retained jobs | `services/mcp/src/types.ts:32-40`; enforced in `services/mcp/src/service.ts:392-393, 527-560, 708-710, 816-817` | `services/mcp/README.md` “Limits and behavior” | Safety/product; values agree. |
| Request body 256 KiB; result/manifest/artifact ≤1 MiB; idle expiration 15 minutes; job TTL 30 minutes; completed-result retention 60 minutes | `services/mcp/src/types.ts:41-45`; transfer checks in `services/mcp/src/http.ts:22-32, 75-82` and `services/mcp/src/service.ts:519-525, 700-739, 777-791` | `services/mcp/README.md` “Limits and behavior” | Safety; agrees. The service keeps state in memory as separately documented. |
| MCP default resource budget: 10 GiB model, 8 GiB declared CPU, 0 GPU, 1,024 context, batch 1, 32 candidates, 8 examples, 96 forwards, 120 seconds, one concurrent experiment | `services/mcp/src/types.ts:46-58`; budget ceiling checks in `services/mcp/src/service.ts:608-615, 844-877` | `services/mcp/README.md` “Limits and behavior”; `docs/execution/handoffs/alter-mcp.md:23-24` | Safety/product; agrees. The 8 GiB estimate is not an OS process memory limit. |
| Tool input elements ≤10,000; tensor page 1–200 (default 100); tensor-name length ≤512; statistics ≤1,000,000 elements (default 100,000); candidate count ≤32 (default 16); each evaluation has 1–8 examples and prompt text ≤8,192 characters | `services/mcp/src/mcp.ts:29-34, 251, 284, 291, 312`; secondary service checks in `services/mcp/src/service.ts:546-590` | `services/mcp/README.md` covers list/statistics and candidate defaults only in broad terms | Safety/product; values are enforced. Most per-field limits are not enumerated in public MCP docs. |
| Bridge accepts at most 4 model paths; stdout capture ≤1 MiB; retained stderr ≤64 KiB; API request timeout 30 seconds; subprocess termination escalation grace 1 second | `services/mcp/src/bridge.ts:79, 137-183, 220-250`; `services/mcp/src/bridge-runtime.ts:41-59` | `services/mcp/README.md` documents four models/session, cancellation and child cleanup | Safety; model count agrees; byte/time implementation details are not listed. |

## Findings and source/document drift

- Browser and native Safetensors shard/tensor caps differ by backend and are
  correctly documented as 64/100,000 for browser versus 128/50,000 for native.
- The browser resource guide, public Dense v1 guide and generated LLM guide
  agree on the user-visible browser caps. The guide does not enumerate the
  browser parser's generic arithmetic ceiling, UI artifact-history bound, or
  exact sample-window constants; these are implementation details above.
- The native architecture and CLI docs cover the published default budgets,
  but omit several hard input/parser bounds recorded in the tables: native
  config/index JSON 2 MiB, evaluation JSON 4 MiB, dataset JSONL 16 MiB and
  1 MiB/line, plus native dimensions/list maximums and capture caps.
- MCP README matches the service defaults at a high level. Tool schema string,
  input-element and per-tool bounds, plus bridge stdout/stderr and request
  timeout bounds, remain source-only details.
- Test totals are a separate documentation discrepancy, not an admission
  limit: `README.md:19` and the opening section of `docs/execution/STATUS.md:8`
  still say 76/76; `docs/memos/2026-12-21-frontend-redesign.md:18` and
  `docs/execution/alter-ui-notion-handoff.md:19` record 81/81; the latest
  `docs/STATUS.md:17,27` and final section of `docs/execution/STATUS.md:61-66`
  record 83/83. The coordinator owns reconciling the canonical test-count
  source after integration; historical dated memos should remain historical.

## Research 001 count check

The checked-in dataset has 96 rows. Its runner groups by condition, template
and alternative token: three task templates × four alternatives = 12 task
groups; one explicit-name control template × four alternatives = 4 control
groups. Each group contains six rows. The report scans 12 layer-0 heads in
each of those 16 groups: 12 × 16 = 192 completed cells, comprising 144 task
and 48 control cells. This agrees with the raw result and generated figure.
The landing page and generated LLM content now retain all-12-head context and
identify Head 10 as the largest-magnitude pooled task mean selected from 12,
without multiple-comparison correction.
