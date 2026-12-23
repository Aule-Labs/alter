# Weight Diff and Conflict Radar implementation report

**Snapshot:** 2026-12-23 UTC
**Branch:** `feat/weight-diff-radar`
**Code/test commit:** `927526ccfcfd65dd5346052605712e6009b516ba`
**Source PR:** [#24](https://github.com/Aule-Labs/alter/pull/24), merged at
`ed48ea0dff04bb063391a2330c310488a7dd3417`.
**Site PR:** [#9](https://github.com/TaxCollector23/ranganbalaji/pull/9), merged at
`9a032b028a0d58c3294c58cc3335447aa0cfb383`.

## What changed

Weight Diff compares two Safetensors sources by exact tensor name. Conflict
Radar compares two candidate deltas against one shared base. Both use bounded
CPU decoding and report weight geometry; neither loads a model for inference,
predicts task behavior, or evaluates merge quality.

The implementation adds versioned shared report contracts, native engine
operations and `alter diff`/`alter radar` CLI commands, and browser Worker
paths in the Workbench. The UI supports Diff, Radar, and native JSON report
loading; it exposes filters, provenance, dtype and noise-floor assumptions,
resource accounting, tensor rows, layer/component views, and JSON/SVG
downloads. The CLI also writes plain text, JSON, or self-contained HTML.

Tensor matching is independent of shard layout. Equal-shaped F32, F16, and
BF16 tensors receive finite metrics. Recognized vocabulary embeddings and
output heads can compare a shared axis-0 prefix. Missing tensors, other shape
mismatches, recognized unsupported dtypes, and non-finite values remain
explicit report rows or warnings. Component mappings are guarded by module
namespace and are comparison labels only. They do not claim pretrained family
execution support.

Native and browser readers validate bounded config/index/header data before
reading selected payload ranges. They process values in chunks, apply local
filters before payload reads, enforce byte/time/count limits, reject unsafe
shard paths, and use exact HTTP Range requests for explicitly supplied remote
sources. The native reader accounts decoded numeric chunk arrays against a
default 256 MiB ceiling; that estimate is not total process memory or RSS.

Native per-head slices require every compared source to have a complete and
identical query-head, KV-head, and head-dimension tuple. Incomplete layouts
omit slices with `head_layout_unavailable`; different complete layouts use
`head_layout_mismatch`. Ordinary metrics remain in either case. Slice counts
are capped before large selector lists are retained.

## Verification evidence

The single canonical local matrix and exact commands are in
[`test-counts.md`](test-counts.md). It ran on the same source and test contents
as code/test SHA `927526c`; the one-line root test registration was present in
the matrix working tree and committed afterward without additional code or
test edits. The pushed PR head `a55d68e` passed both source CI jobs on GitHub
Actions run `51463193697`. The first JavaScript run failed because the CI job
had not installed the native engine's declared `regex` dependency. The PR
added Python 3.12 setup and an editable install of the engine's core
dependencies; its corrected exact-head rerun passed.

- JavaScript tests: **167/167 passed** (root contracts/research 43, CLI 5,
  WebGPU 97, web guide 3, MCP 19).
- Native pytest: **279/279 passed**.
- Workspace build and lint passed. The build had no TypeScript or Vite
  warnings. Ruff check and seven-file changed-scope format check passed.
- The full-tree Ruff format check is not clean: 28 files would be reformatted
  and 14 are already formatted. Two touched files, `cli.py` and the PDF
  generator, are already unformatted on `origin/main`; unrelated formatting
  churn was left out.
- Browser Playwright/axe passed 12 Landing/Workbench route and viewport cases
  at widths 320, 375, 768, 1024, 1280, and 1920 px in light mode. A separate
  loaded synthetic fixture check at 375 px confirmed a 375 px document width
  and table-local horizontal scrolling.
- The Python wheel built; its SHA-256 and the Node package dry-run are recorded
  in `test-counts.md`.
- Four after screenshots were visually reviewed: Landing and Workbench at
  1280 px and 375 px. Files are under
  `/Users/rangan/AIOS/alter/screenshots/weight-diff-after/`.
- The static-site PR's two Vercel project checks passed. Production returned
  HTTP 200 for Landing, Workbench, `llms.txt`, `robots.txt`, `sitemap.xml`,
  and the Dense format guide. GPTBot, OAI-SearchBot, and ChatGPT-User each
  received HTTP 200 for the Landing and `llms.txt`; the root robots policy
  explicitly allows those agents and all user agents.
- Production Playwright/axe passed the same 12 route-width cases. A separate
  production Workbench smoke confirmed the Diff, Radar, and JSON-report
  controls, ran the bundled synthetic Radar fixture, and observed two tensor
  report rows with no page errors.

## Limits and release evidence

No model was downloaded or run. The bundled comparison fixture is synthetic.
The browser matrix used `ALTER_SKIP_RUNTIME_PROBE=1`; device probing, dark
mode, live remote-source behavior, physical GPU parity/performance, and
pretrained inference were not established. The full Ruff format tree has
pre-existing differences documented in `test-counts.md`. Vercel preview access
was protected and was not counted as route evidence. Exact source and site
merges, production routes, crawler responses, and production browser evidence
are recorded above and in [`run-report.md`](run-report.md).

## Safety decisions

- Keep model-family recognition separate from inference support.
- Keep incomplete or disagreeing source head layouts out of native head-slice
  output while retaining ordinary tensor metrics.
- Treat conflict labels as geometry heuristics and keep noise floors and
  resource accounting visible in reports.
- Do not commit model files or fetch a complete remote checkpoint.

The architecture decision is recorded in
[`ADR-0003`](../decisions/ADR-0003-streaming-weight-diff-and-conflict-radar.md).
