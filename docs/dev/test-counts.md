# Canonical integrated test counts

This is the single current test-count source. Historical memos keep their
original counts and refer here when a current total is needed.

**Source tree tested:** `81560d8dcf886bbff028585897108009ae912068`

**Run date:** 2026-12-22 UTC

**Environment:** Node.js 26.13.0; Python 3.12.16 (`/tmp/alter-py-env`); Ruff 0.17.8.

## Results

| Check | Result | Breakdown or scope |
| --- | ---: | --- |
| JavaScript workspace tests | **149/149 passed** | Contracts/research 33; CLI 5; WebGPU 89; web guide 3; MCP 19 |
| Native Python tests | **218/218 passed** | `tests/native` |
| Workspace build | **Passed** | Shared, SDK, WebGPU, web, MCP; no TypeScript or Vite warnings |
| Lint | **Passed** | `npm run lint` |
| Ruff check | **Passed** | Engine and native test sources |
| Ruff format check | **Passed** | Research-statistics and run-receipt implementation/tests |
| Browser route and accessibility check | **12 cases passed** | Landing and Workbench, six widths, light mode; axe WCAG 2.0/2.1 A/AA |
| Diff whitespace check | **Passed** | `git diff --check` |

## Exact commands

```sh
npm run build
PATH=/tmp/alter-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-py-env/bin/python npm test
PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m pytest -q tests/native
npm run lint
PATH=/tmp/alter-py-env/bin:$PATH ruff check packages/engine tests/native
PATH=/tmp/alter-py-env/bin:$PATH ruff format --check packages/engine/src/alter_engine/research_stats.py packages/engine/src/alter_engine/run_receipts.py tests/native/test_research_stats.py tests/native/test_run_receipts.py
npm run test:browser -w @alter/web
git diff --check
```

The Node suite includes deterministic synthetic fixture and mocked-browser
tests. It did not download or run a pretrained checkpoint. In headless Chromium,
WebGPU was unavailable and the fixed matmul/prefill probe did not run; these
results provide no physical GPU performance or parity evidence. The browser
matrix was a local source-build check, not a production deployment check.

The exact source commit above predates this documentation-only closeout. The
source release PR's exact-head CI is tracked separately in
[`docs/dev/run-report.md`](run-report.md). Do not combine counts from different
commits into this record.
