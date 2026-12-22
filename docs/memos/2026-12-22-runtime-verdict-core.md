# Runtime verdict and WebGPU tiling memo

Date: 2026-12-22

## What changed

- Added resource-bounded tiled Dense v1 matmul. The implementation selects a bounded tile from the adapter's per-buffer limit and preserves a scalar parity path when a requested allocation cannot fit.
- Added a runtime verdict helper that estimates model requirements, evaluates every native backend using its reported available memory, detects arithmetic overflow, and keeps the verdict unknown when cumulative browser capacity is not observable.
- Documented the Phase 0 runtime-limit inventory and Research 001 selection context in `docs/dev/audit-limits.md` and related research docs (carried by the base Phase 0 PR).
- Documented the public crawler allow policy for the static site. This records the desired policy and current request evidence; it is not itself a deployed robots change.

## Why

The old WebGPU dense path allocated an entire output buffer without first deriving a safe tile size. Model runtime verdicts must distinguish known backend capacity from per-resource limits and avoid presenting a browser adapter limit as free GPU memory. Research copy must describe the full 12-head selection context and the unit behind the reported 192 cells.

## Verification

Commands run on `codex/runtime-core-stack` at commit `fb55868` (base PR #8 head `f1731ac`):

- `env PATH=/tmp/alter-py-env/bin:$PATH npm test` — passed, 96/96 JavaScript tests across contracts/research (19), CLI (4), WebGPU/browser (52), web guide (2), and MCP (19).
- `env PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native` — passed, 98/98.
- `npm run build` — passed for shared, SDK, WebGPU, web and MCP workspaces; Vite and TypeScript reported no warnings.
- `npm run lint` — passed (Oxlint exit 0).
- `git diff --check` — passed.

The counts are branch-local interim evidence and must be replaced with the final integrated counts from one commit. This branch has not yet received GitHub CI evidence.

## Failures and unresolved risks

- No physical WebGPU adapter or CUDA device benchmark was available. Device claims remain synthetic-test-only for WebGPU and unverified for CUDA.
- WebGPU reports adapter per-resource limits, not total free GPU memory. The verdict remains unknown if cumulative capacity is not observable.
- The shared metadata-reader and native adapter branches have separate security findings under correction. The Workbench has not yet wired Tier 0 metadata before the 3 GB execution cap.
- No preview or production deployment has run for this rollout.
- API-only model execution remains out of scope under the detailed local-first specification. No remote inference was attempted.

## Next action

Keep this branch stacked on Phase 0 PR #8, push it as a draft PR, review both code and CI, then integrate the metadata/device/adapters/UI branches through PRs. Re-run the full test and browser/accessibility matrix on one integrated commit before refreshing counts or deploying.
