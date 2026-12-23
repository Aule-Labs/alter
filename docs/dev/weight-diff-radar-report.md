# Weight Diff and Conflict Radar implementation report

**Snapshot:** 2026-12-23 UTC  
**Branch:** `feat/weight-diff-radar`  
**Code/test commit:** `927526ccfcfd65dd5346052605712e6009b516ba`  
**Release state at local verification:** not yet pushed; no PR, merge, or deployment.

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
test edits. The results are local, not pushed-head CI.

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

## Limits and remaining release evidence

The browser matrix used `ALTER_SKIP_RUNTIME_PROBE=1`; runtime device probing,
dark mode, remote-source behavior in a live host, physical GPU parity and
performance, and model inference were not established. No pretrained model
was downloaded or run. The bundled comparison fixture is synthetic.

The exact pushed-head GitHub CI result, merge, rebuilt static bundle, site PR,
production routes, crawler responses, and production Playwright/axe checks
remain release gates. Do not mark this feature deployed until those checks
are recorded against their actual commits.

## Safety decisions

- Keep model-family recognition separate from inference support.
- Keep incomplete or disagreeing source head layouts out of native head-slice
  output while retaining ordinary tensor metrics.
- Treat conflict labels as geometry heuristics and keep noise floors and
  resource accounting visible in reports.
- Do not commit model files or fetch a complete remote checkpoint.

The architecture decision is recorded in
[`ADR-0003`](../decisions/ADR-0003-streaming-weight-diff-and-conflict-radar.md).
