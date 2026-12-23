# Engineering memo: Weight Diff and Conflict Radar

**Date:** 2026-12-23 UTC  
**Branch:** `feat/weight-diff-radar`  
**Code/test commit:** `927526ccfcfd65dd5346052605712e6009b516ba`  
**Status:** implementation and local verification complete; push, exact-head CI,
merge, static-site release, and production verification are pending.

## Changed and why

Added CPU-streaming Diff and Conflict Radar operations across shared versioned
contracts, native engine and CLI, browser Worker, and the Workbench. Reports
compare Safetensors values and label their assumptions; they do not run models
or claim that tensor geometry predicts behavior. The UI can inspect local files
or explicit Range sources, use a labelled synthetic fixture, and load native
JSON reports.

Follow-up fixes now align native and browser canonical component naming,
conservatively map ambiguous tensor names to `other`, and prevent native
per-head slices unless every source has the same complete validated layout.
The loaded synthetic report table now stays within the mobile viewport.
Detailed implementation and support limits are in
[`weight-diff-radar-report.md`](../dev/weight-diff-radar-report.md); one
canonical set of local counts and commands is in
[`test-counts.md`](../dev/test-counts.md).

## Verification

The final local matrix ran at parent `66b06f7` with the same code/test contents
as `927526c`; only the one-line root registration of shared contract tests was
committed afterward. No code or test edits followed that matrix.

- `npm run build`: passed, no TypeScript or Vite warnings.
- `npm run lint`: passed.
- Workspace JavaScript tests: **167/167 passed**.
- Native pytest: **279/279 passed** under Python 3.12.16.
- Ruff check and changed-file Ruff format check: passed.
- Full-tree Ruff format check: not clean; 28 files would reformat and 14 are
  already formatted. Pre-existing unformatted `cli.py` and PDF generator were
  left without unrelated formatting changes.
- Playwright/axe: **12/12** Landing/Workbench route-width cases passed at
  320, 375, 768, 1024, 1280, and 1920 px in light mode. A loaded fixture check
  at 375 px passed with no page overflow and a horizontally scrollable table.
- Python wheel build, npm package dry run, and `git diff --check`: passed.
- Four full-page after screenshots were reviewed at 1280 px and 375 px for
  both routes. They are stored under
  `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/`.

Exact commands, environment, artifact hash, and screenshot paths are in the
canonical count record. No model, runtime probe, or performance benchmark ran.

## Risks and next action

The native decoded numeric working-set figure is accounting for chunk arrays,
not total process memory. Browser runtime-source probing was skipped. Dark mode,
live remote sources, physical GPU behavior, pretrained inference, exact-head
GitHub CI, and production deployment are not established.

Push this branch and open the source PR. Wait for every CI job on the exact
pushed head. After it merges, build the static Workbench bundle from source
main, stage it only into the separate portfolio repository, run the site
checks, merge its PR, then verify production routes, crawler responses, and
Playwright/axe. Update `docs/STATUS.md`, this memo, and the handoff with the
actual release commits and outcomes.
