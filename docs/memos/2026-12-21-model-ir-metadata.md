# Engineering memo: model IR, metadata inspection, and memory estimates

Added versioned TypeScript and Python model-spec/report contracts, canonical
hook descriptors, and a model-derived memory estimator. The estimate reports
exact Safetensors weight bytes separately from KV cache, one-layer activation
workspace, requested hook capture storage, and the configured 20% overhead.
KV cache uses the configured KV-head count. It does not claim a device fit or
derive free GPU memory.

Added local and explicit HTTP-range metadata readers. They read bounded config,
index, and Safetensors header bytes and never fetch tensor payloads. Reports
scope hashes to config/index content and each Safetensors prefix plus header.
The required config and supported architecture information remain explicit;
unknown families are inspectable but reported as not yet supported. Metadata
inspection can describe files above the separate execution-size cap.

Added shared runtime limits v1: 16 MiB per header, 32 MiB aggregate headers,
1 MiB config JSON, 256 KiB JSON control request, and 120 seconds per
operation. Browser and native readers load the same checked-in JSON; the
engine wheel includes its package-data copy. Legacy browser/native shard and
tensor-count caps remain backend-specific. Browser Blob structured-clone
messages do not use the serialized JSON request cap.

Verification on the phase 1–3 worktree:

- `npm run build` — passed across all workspaces; no TypeScript or Vite
  warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src npm test` —
  97/97 JavaScript tests passed (contracts/research 24, CLI 4, WebGPU 48, web
  guide 2, MCP 19).
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m
  pytest -q tests/native` — 121/121 passed.
- Targeted Ruff and `npm run lint` — passed.
- `git diff --check` — passed.
- `pip wheel --no-deps --no-build-isolation --wheel-dir
  /tmp/alter-wheel-check packages/engine` — passed; inspected wheel includes
  `alter_engine/runtime-limits.v1.json`.

An earlier test invocation selected system Python 3.9, which lacks
`typing.Self`; rerunning with the existing Python 3.12 environment above
passed. No model weights, CUDA/MPS device, or real remote model endpoint were
used. The metadata tests use deterministic fixtures, so this does not establish
pretrained inference support or physical GPU behavior. Reader and estimator
results are metadata/resource estimates, not proof that a model will execute.

Next action: integrate the contract into the independently owned native
adapter/runner and Workbench protocol branches, then have the coordinator run
the full integrated verification matrix. Branch commit `278da0a` contains the
phase 1–3 implementation; security hardening follow-up is recorded below.

## Security hardening follow-up

Remote browser range reads now consume streamed chunks into a buffer capped at
the requested interval, cancel the response stream on overflow and status,
range, content-length, or body-length mismatch, and never call `arrayBuffer()`
on a Range response. Native config/index/range reads stream through `read1`,
set the underlying socket timeout to the remaining absolute deadline before
each read, and check the deadline after each read. The default remote path runs
in a child process that the parent kills and reaps when its deadline expires,
including while DNS, connect, or response headers block. An injected opener is
kept for tests/integrations and receives only cooperative in-process deadline
checks. Slow-drip body and slow-header regression tests confirm that neither
per-read timeout resets nor a blocked response header can extend the default
operation. Both implementations check deadlines before and after report
construction and at the final return. Parsing, hashing, and report
materialization are bounded by the metadata already accepted but cannot be
preempted mid-operation; if they finish late, inspection returns
`OPERATION_TIMEOUT`. Shared v1 header,
aggregate-header, config/index, and operation limits are hard ceilings across
metadata-reader options and the direct browser Safetensors-header API; callers
can lower them. The default Python wrapper validates every public numeric
limit in the parent before it creates the worker.

The browser retains no more than a requested Range interval and cancels as
soon as an oversized stream chunk is observed. Fetch may deliver one
oversized chunk to JavaScript before that check; cancellation prevents later
delivery but cannot preempt that already-delivered allocation.

Follow-up verification:

- `./node_modules/.bin/vitest run --root . tests/browser/metadata-reader.test.ts tests/browser/safetensors.test.ts` — 26/26 passed, including oversized range cancellation, mismatched range cancellation, shared-ceiling overrides, and timeout on late digest completion.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native/test_metadata_reader.py` — 18/18 passed, including shared-ceiling overrides, pre-spawn numeric validation, slow-drip deadline enforcement, timeout on late report finalization, successful default-worker ranges, and slow-header child termination/reaping.
- `npm run build` — all workspaces passed without TypeScript/Vite warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src npm test` — 102/102 JavaScript and Node tests passed across contracts/research, CLI, WebGPU, web guide, and MCP.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native` — 127/127 passed.
- Targeted Ruff, `npm run lint`, and `git diff --check` — passed.
- Engine wheel built successfully; the wheel contains `metadata_reader.py`, `metadata_worker.py`, and the packaged shared runtime-limits JSON.

The first Python ceiling regression run identified that the local metadata
reader still accepted an override above the common cap; this was fixed before
the passing runs. One initial Vitest command passed runner flags through npm
incorrectly and discovered Node test files as Vitest suites; the direct Vitest
command listed above passed.

## Estimator and cap audit follow-up

The memory estimator now rejects tied-weight self-links and cycles, counts
valid alias chains once, and recognizes only explicit matching name pairs for
the families whose tied embedding layout is defined. Missing or mismatched
pairs and aggregate-only descriptors keep all supplied bytes and lower the
weight confidence to `estimate`. Missing KV-head fields use the pinned
Transformers 4.57.6 defaults documented in `docs/models/memory-estimator.md`;
unknown or incompatible layouts stay unknown.

The shared runtime-limits JSON now records the unchanged backend caps under
`modelMetadata.browser` (64 shards, 100,000 tensors) and
`modelMetadata.native` (128 shards, 50,000 tensors). The TypeScript browser
metadata reader and Python native parser consume those values. Adding these
fields is pre-release work in the still-draft PR #11; the JSON contract keeps
its existing `schemaVersion: "1.0"` and validation rules.

The native CLI now has `alter inspect <path>` for local Tier 0 inspection via
`inspect_model_metadata`. It reports config and Safetensors-header information
without loading tensor payloads or downloading a model. The existing
`alter model inspect` execution-manifest command remains available. When the
estimator deduplicates tied embeddings based only on a config declaration and
matching names/shapes/dtypes, the weights term is now `estimate` and reports
that resident parameter sharing cannot be verified from metadata.

## Rebased PR #11 verification

The implementation was rebased on `origin/main` and checked at local commit
`aa7c3da` before push:

- `npm run build` — passed across shared, SDK, WebGPU, web/Vite, and MCP; no
  TypeScript or Vite warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src npm test` —
  passed 135/135: 28 root contract/research, 5 CLI, 81 browser/WebGPU, 2 web
  guide, and 19 MCP tests.
- `PYTHONPATH=packages/engine/src /tmp/alter-py-env/bin/python -m pytest -q tests/native`
  — passed 144/144, including the local synthetic GPT-2 execution tests.
- `npm run lint` — exited 0; it emitted one existing
  `no-unused-vars` warning for `GPUBufferLike` in
  `tests/browser/device-benchmark.test.ts`.
- `PATH=/tmp/alter-py-env/bin:$PATH ruff check packages/engine/src/alter_engine tests/native`
  — passed with Ruff 0.17.8.
- `git diff --check` — passed.
- An extra `ruff format --check packages/engine/src/alter_engine tests/native`
  was not part of CI and reported 24 existing Python files would be
  reformatted; two were already formatted. No bulk reformat was applied.

GitHub CI run [51123654718](https://github.com/Aule-Labs/alter/actions/runs/51123654718)
passed on pushed source head `c66060f75445ebce8c4b032e5fa81eae57bc13ab`:
the JavaScript job passed lint, build, npm tests, and the CLI package dry-run;
the native job passed the native dependency install, Ruff check, and pytest.
This work is not merged or deployed. No pretrained Llama, Mistral, Qwen, or
Pythia inference is claimed.

## Canonical embedding boundary correction

Corrected the v1 `embed` hook description to mean the embedding stream at the
input to the first transformer layer. Positional information may be combined
with token embeddings or encoded in attention, so the shared definition covers
both GPT-2-style learned position embeddings and RoPE families. The Python and
TypeScript descriptors now match, and the JSON Schema rejects the superseded
position-summed wording. Focused native model-spec tests passed (11/11), the
contract suite passed (21/21 after rebuilding `@alter/shared`), and full gates
passed: `npm run build`, `npm test` (102/102 across Node/Vitest suites),
`python -m pytest -q tests/native` (127/127), targeted Ruff, `npm run lint`,
and `git diff --check`. No family execution or pretrained inference support is
claimed by this metadata boundary correction.
