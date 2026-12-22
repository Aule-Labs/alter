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
- Added a pre-copy float32 capture-byte check for family parity hooks, keeping
  the post-conversion guard as a second check. Adapter fixture evidence remains
  separate from pretrained and intervention support.
- Reused the shared Python `CANONICAL_HOOK_NAMES` in the family adapter
  registry and assert the fixture manifest's Torch release version while
  ignoring local wheel build suffixes (`2.16.0+cu132` versus `2.16.0`).
- Added an explicit Python 3.12+ guard to the full native test suite. The
  package itself still declares support for Python 3.11+.

## Verification

- `/tmp/alter-py-env/bin/python -m pytest -q tests/native/test_runner.py tests/native/test_family_adapters.py`
  — **32 passed**.
- `/tmp/alter-py-env/bin/python -m pytest -q tests/native` — **161 passed**.
- `/tmp/alter-py-env/bin/ruff check packages/engine tests/native` — passed.
- `npm run lint` — passed.
- `npm run build` — passed; TypeScript and Vite emitted no warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH npm test` — **102 passed** across shared,
  research, CLI, browser, web guide, and MCP suites.
- `git diff --check` — passed.
- Regression coverage includes shared-limit values, runner deadline clamping,
  request-line closure without draining, huge config rejection before model
  allocation, hook-output rejection before CPU copying, and exact canonical
  hook vocabulary equality.
- Previous GitHub Actions run `50940357246` ran 119 passed, 1 skipped, and 7
  failed because it compared the full Torch wheel string `2.16.0+cu132` with
  manifest release `2.16.0`. The fixture now records the release-version
  policy and asserts the normalized value. Run `50944324575` was in progress
  on head `ea1367d` before the final metadata deadline follow-up; pushing the
  current head will trigger CI for the exact final tree.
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

The branch contains metadata PR #11's contract commit as local cherry-pick
`9fa29e8`, reader-limit hardening (`afff48a5` applied as `0796549`), and final
metadata deadline checks (`bd10bb3` applied as `4ce8c11`). PR #9 remains based
on `main` so its CI workflow runs. The coordinator should merge #11 first or
account for the shared dependency commits when reviewing the final tree diff.

## Next action

Commit and push the runner/adapter integration to PR #9, wait for both CI jobs,
then have the coordinator review the combined tree against metadata PR #11.
Keep PR #9 draft until the branch dependency and final CI result are clear.
