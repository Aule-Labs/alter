# ADR-0003: Stream weight comparisons as a separate analysis path

- Status: Accepted
- Date: 2026-12-23

## Context

Users need to compare checkpoint weights and inspect how two candidate weight
changes relate. Existing Safetensors metadata inspection deliberately does not
read tensor payloads, and existing model-family adapters do not establish
behavioral support for every family whose names can be recognized. Loading an
entire checkpoint into memory or presenting weight geometry as model behavior
would violate Alter's resource and evidence boundaries.

## Decision

- Add separate CPU-only Weight Diff and Conflict Radar operations. They read
  only selected Safetensors tensor ranges after bounded config/index/header
  validation and process the values in bounded chunks.
- Match tensors by exact name across shard layouts. Compare only equal shapes
  or recognized axis-0 vocabulary resizes, and report missing, mismatched,
  unsupported-dtype, and non-finite cases explicitly.
- Decode F32/F16/BF16 to float32, accumulate statistics in float64, and use
  explicit dtype-specific absolute noise floors. Record the actual threshold
  per tensor.
- Keep report formats separate from execution capability. Canonical family
  names and weight comparisons do not enable pretrained inference or
  interventions for that family.
- Publish versioned shared report schemas. The browser uses a cancellable
  Worker with `File.slice()`/HTTP Range and applies existing metadata caps. The
  native CLI uses the existing parser, shard, tensor, source-byte, and timeout
  limits, with a 256 MiB accounted decoded numeric working-set ceiling that
  callers may lower. This is not a total-process-memory cap; metadata and
  retained report structures consume additional memory.
- Label conflict categories and merge advisories as weight-geometry heuristics;
  they do not evaluate merge quality or model behavior.
- Bound user regex filters before compilation to at most 256 patterns of at
  most 4,096 characters each, use a 10 ms per-name search timeout, and enforce
  the operation deadline during header-name filtering.
- Bound optional head-slice output to at most 4,096 query/KV heads and a
  4,096-wide head dimension in config, 4,096 slices per tensor, and 25,000
  slices per run. Record `maxHeadSlices` in every report's `limitsApplied` and
  reject over-cap requests before retaining selector objects.
- Emit head slices only when every compared source provides a complete and
  identical `(query_heads, kv_heads, head_dim)` layout. Omit slices with the
  structured `head_layout_unavailable` or `head_layout_mismatch` warning when
  layouts are incomplete or differ; preserve ordinary tensor metrics.

## Consequences

The feature can compare large files without intentionally retaining full
checkpoints in memory, but a selected remote tensor range still consumes
network allowance and time. Remote sources must honor exact Range requests;
credential-bearing URLs are rejected or redacted from saved output. A report
can identify statistical differences but cannot determine what those changes
do to predictions. Behavioral claims still require a supported execution path
and explicit evaluation inputs. Regex and head-slice limits reject some very
large but otherwise valid filters or head layouts; they keep bounded work and
report size explicit.

## Evidence

Implementation, exact-head CI, and production evidence are recorded in
[`docs/dev/weight-diff-radar-report.md`](../dev/weight-diff-radar-report.md),
[`docs/dev/test-counts.md`](../dev/test-counts.md), and
[`docs/dev/run-report.md`](../dev/run-report.md). Source PR #24 passed both
required jobs before merge. Site PR #9 passed both Vercel project checks, and
the deployed routes and browser interaction were checked in production.
