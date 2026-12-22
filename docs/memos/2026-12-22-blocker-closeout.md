# Integrated blocker closeout

Date: 2026-12-22 UTC. The source tree under review is
`81560d8dcf886bbff028585897108009ae912068` on
`codex/alter-product-rebased`.

## What changed and why

Reconciled the current integration against merged source PRs #9, #11, #14,
#16, #17, #18, and #19. The shared shard/tensor caps, metadata-only Tier 0
inspection, family fixture adapters, reduced-context runtime verdict,
selection-aware statistics, and reproducible run receipts are present. The
Workbench displays model-derived memory terms and their assumptions, and keeps
browser total free memory unknown. Head 10 copy in the staged static bundle
states the 12-candidate selection context.

Added one exact-commit test-count record, one current integration run report,
updated the current README/status/progress and limit-audit references, and
replaced the stale source blocker list with the remaining source/site/record
release gates and explicit unsupported boundaries.

## Verification

On the exact clean source tree `81560d8dcf886bbff028585897108009ae912068`:

- `npm run build` passed across all five workspaces without TypeScript or Vite
  warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test`
  passed 149/149 (33 contracts/research, 5 CLI, 89 WebGPU, 3 web-guide, 19 MCP).
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native`
  passed 218/218.
- `npm run lint`, Ruff check/format, `git diff --check`, and the 12-case
  Playwright/axe route matrix passed.
- Headless Chromium had no WebGPU adapter; its fixed benchmark was unavailable.
  No physical WebGPU, CUDA, or broad pretrained-family result is claimed.

The first Ruff format invocation used two nonexistent test paths and exited
nonzero; the corrected invocation targeted `tests/native/test_research_stats.py`
and `tests/native/test_run_receipts.py` and passed. No code or test failure
remains.

## Remaining gates and risks

Source PR #20 is open at `81560d8dcf886bbff028585897108009ae912068`, and its
two required CI jobs passed on run `51139316949`. The static-site branch must
be refreshed from merged source, tested on a Vercel preview, merged, and checked
in production. Then regenerate and inspect the Full Summary PDF and update
AIOS/Notion with the actual release evidence.
Render MCP deployment and npm publication are separate and have not been
performed. Unsupported execution families and physical hardware boundaries are
listed in `docs/STATUS.md` and `docs/testing/verification-matrix.md`.

## Next action

Recheck the current count-document PR head, merge source PR #20, rebuild the static
bundle from merged `main`, then verify preview and production before closing
this memo.
