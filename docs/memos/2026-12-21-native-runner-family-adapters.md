# Native runner and family adapter memo

## What changed and why

- Added `alter-engine-runner`, a versioned local JSON-lines interface over
  stdin/stdout. It rejects remote model URLs, retains local-only
  `trust_remote_code=False` loading, and reports model file digests, manifest
  fingerprint, package versions, requested/actual device, and parameter dtype.
- Wired the runner and native Tier 0 reader to shared runtime-limits v1:
  16 MiB per header, 32 MiB aggregate headers, 1 MiB config/index JSON, a
  256 KiB runner request line, and a 120-second runner operation ceiling.
  Browser structured-clone Blob and typed-array messages have no serialized
  request-byte cap. Legacy native CLI experiment budget remains 30 minutes.
- Added an operation deadline that includes runner metadata preflight and
  identity hashing. Requests with shorter budgets stay shorter; requests over
  the shared ceiling are clamped. An oversized unterminated JSONL request is
  rejected and closes the stdio session without waiting for a newline.
- Bound local adapter loading before Transformers allocates model weights:
  parse bounded config and Safetensors metadata, estimate model construction
  bytes from config dimensions, reserve two float32-equivalent parameter
  copies, and check available host and selected CUDA or MPS memory. This
  admission estimate is not a measured peak-memory guarantee.
- Fixed the host-memory probe so it uses Unix `sysconf` first and
  `psutil.virtual_memory().available` as a measured fallback. Added psutil to
  the native extra (>=5.9.8,<8) and pinned 7.2.2 in verification. If both
  sources are unavailable or invalid, the adapter now fails with
  `MEMORY_BUDGET_EXCEEDED`; the 32 GiB policy ceiling is never treated as
  measured RAM. Added regression tests for unknown RAM and measured low RAM.
- Added a pre-copy float32 capture-byte check for family parity hooks, keeping
  the post-conversion guard as a second check. Adapter fixture evidence remains
  separate from pretrained and intervention support.
- Reused the shared Python `CANONICAL_HOOK_NAMES` in the family adapter
  registry and pinned CI to the CPU-only Torch 2.16.0 wheel index. Replaced
  RNG-based synthetic parameters with a recorded integer formula so the
  seven Safetensors fixture hashes do not depend on PyTorch RNG behavior or
  CPU architecture.
- Added an explicit Python 3.12+ guard to the full native test suite. The
  package itself still declares support for Python 3.11+.

## Verification

- `/tmp/alter-cpu-verification/bin/python -m pytest -q tests/native/test_family_adapters.py`
  — **24 passed**, including the unknown-memory, sysconf-priority, and low-memory regressions.
- `/tmp/alter-cpu-verification/bin/python -m pytest -q tests/native` — **164 passed**.
- `/tmp/alter-cpu-verification/bin/ruff check packages/engine tests/native` — passed.
- The exact CPU-only CI install sequence was repeated in a fresh local
  Python 3.12 environment at `/tmp/alter-cpu-verification`; it reported Torch
  `2.16.0` with `torch.version.cuda is None`, and the family fixture test passed
  **24/24**, including all seven stored hashes and parity outputs.
- `npm run lint` — passed.
- `npm run build` — passed; TypeScript and Vite emitted no warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH npm test` — **102 passed** across shared,
  research, CLI, browser, web guide, and MCP suites.
- `git diff --check` — passed.
- Regression coverage includes shared-limit values, runner deadline clamping,
  request-line closure without draining, huge config rejection before model
  allocation, hook-output rejection before CPU copying, exact canonical hook
  vocabulary equality, unknown host-memory fail-closed behavior, and measured
  low-memory rejection.
- GitHub Actions run `50944836459` ran 164 passed, 1 skipped, and 7 failed:
  every failure was a seeded family fixture weight-hash mismatch from a CUDA
  wheel. CI now installs Torch from the official CPU-only index and the fixture
  asserts `torch.version.cuda is None`. A follow-up CPU-only Linux run,
  `50945839084`, still differed from the seeded local hashes because CPU
  architecture affected RNG initialization. The family fixtures now use the
  integer initializer and `test_family_adapters.py` passes **24/24** in the
  exact local CPU-only environment. PR #9 head `f3ca00f` then passed CI run
  `50947007172`: the
  native job passed Ruff and all 161 native tests; the JS job passed lint,
  build, all tests, and package dry-run. GitHub annotated a Node 20 action
  runtime deprecation and an unused `GPUBufferLike` test import; both jobs
  succeeded before the host-memory fail-closed follow-up. PR #9 commit
  `0011971` passed CI run `50949550259`: the native job installed CPU-only
  Torch and pinned psutil 7.2.2, then passed Ruff and all native tests; the JS
  job passed lint, build, all tests, and package dry-run. The current local
  branch passes **164/164** native tests and Ruff.
- The first local `npm test` used the system Python 3.9 and failed the CLI and
  MCP subprocess checks. Re-running with the verified Python 3.12 environment
  first on `PATH` passed all 101 JavaScript/workspace tests.

## Failures and limits

Pretrained checkpoints, Llama/Mistral/Qwen2/GPT-NeoX experiments and
interventions, CUDA parity, and MLX remain unverified or unsupported. MPS
coverage is one local GPT-2 fixture on this host. The family fixture parity
check does not establish broad architecture compatibility beyond the tested
Transformers release and tiny configurations. The memory admission estimate
does not account for every allocator or transient copy; it is a conservative
pre-allocation gate, not a runtime guarantee.

## Rebased PR #9 verification

After PR #11 merged at `b31b9c465d3d404702565b43c45d47245ebbac06`, PR #9 was
rebased onto the new `origin/main`. The older PR #9 metadata-limit commit was
already superseded by #11's stricter shared contract and bounded reader,
including the killable default native remote-reader process, backend-specific
count caps, and later-finalization deadline checks. Those newer #11 files and
their regression tests were retained; the native-runner and adapter commits
then rebased cleanly. The compatibility matrix now distinguishes synthetic
fixture loader/hook parity from pretrained inference and native experiment
support for Llama, Mistral, Qwen2, and GPT-NeoX/Pythia.

Local verification on the rebased implementation tree (`7ca57b8`, before the
documentation-only compatibility correction) passed:

- `npm run build` — all five workspaces; no TypeScript or Vite warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src npm test`
  — 135/135 across contracts/research (28), CLI (5), WebGPU (81), web guide
  (2), and MCP (19).
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m
  pytest -q tests/native` — 184/184.
- `npm run lint` — exit 0 with one existing unused-import warning for
  `GPUBufferLike` in `tests/browser/device-benchmark.test.ts`.
- `/tmp/alter-py-env/bin/ruff check packages/engine/src/alter_engine
  tests/native` — passed.
- `pip wheel --no-deps --no-build-isolation --wheel-dir /tmp/alter-pr9-wheel
  packages/engine` — passed; the wheel contains the shared runtime-limits JSON
  and native runner/family adapter modules.
- `git diff --check` — passed on the code tree before the documentation-only
  compatibility correction; the complete final diff check passed afterward.

Family evidence remains deterministic local fixture parity only for the
non-GPT-2 families. It does not establish pretrained inference or native
experiment support. The rebased code head `bbee802b01f211901f5163f7edc56336975eec7b`
passed exact-head GitHub CI run [51126725591](https://github.com/Aule-Labs/alter/actions/runs/51126725591)
for both JavaScript packages and the native engine. A later documentation-only
follow-up is covered by its own exact-head CI before merge.
