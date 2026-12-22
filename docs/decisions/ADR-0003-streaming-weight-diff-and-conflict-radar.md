# ADR-0003: Stream weight comparisons as a separate analysis path

- Status: Proposed pending integrated verification
- Date: 2026-12-22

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
  limits, with a 256 MiB decoded working-set ceiling that callers may lower.
- Label conflict categories and merge advisories as weight-geometry heuristics;
  they do not evaluate merge quality or model behavior.

## Consequences

The feature can compare large files without intentionally retaining full
checkpoints in memory, but a selected remote tensor range still consumes
network allowance and time. Remote sources must honor exact Range requests;
credential-bearing URLs are rejected or redacted from saved output. A report
can identify statistical differences but cannot determine what those changes
do to predictions. Behavioral claims still require a supported execution path
and explicit evaluation inputs.

## Evidence

Implementation and integration evidence will be recorded in
[`docs/dev/weight-diff-radar-report.md`](../dev/weight-diff-radar-report.md)
and the canonical test-count source after exact-head verification. Until then,
the decision remains proposed.
