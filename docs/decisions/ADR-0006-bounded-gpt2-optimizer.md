# ADR 0006: Bounded GPT-2 optimization with one held-out gate

- Status: accepted
- Date: 2026-12-26

## Context

Alter's existing component scan ranks isolated interventions on supplied
examples. It does not select a cumulative intervention stack, reserve an
independent final evaluation set, test unrelated capability regressions, or
report a statistical gate. The user requires autonomous candidate selection
and rejection of unsuccessful changes. Native inference is CPU-only, and the
original checkpoint must remain intact.

## Decision

- Implement the first optimizer for verified GPT-2-compatible checkpoints on
  CPU. Generate a deterministic, bounded candidate pool from a caller-selected
  set of supported intervention methods and layers.
- Use development objective and development regression sets for iterative
  search. Reload the original checkpoint for each candidate and remove all
  temporary hooks/masks in `finally` blocks.
- Do not use held-out data to rank, retry, or choose candidates. After search,
  evaluate the final cumulative proposal once against the held-out objective
  and held-out regression sets. Reject the complete proposal if the objective,
  regression, or statistical gate fails.
- Require explicit dataset id, revision, split, source label, and a SHA-256 of
  the complete `EvaluationSpec` serialized with RFC 8785/JCS. Validate those
  hashes before loading Transformers weights. Reject exact semantic row
  overlap between development and held-out sets. Dataset source and split
  independence remain caller-attested; hashes and row-disjointness cannot
  prove provenance.
- Support paired target-token probability, logit-difference, and cross-entropy
  objectives. Reject perplexity in this optimizer because its current
  aggregate is not the mean of paired per-example perplexities.
- Require both a one-sided paired sign-flip test and a one-sided paired
  bootstrap lower bound to clear the configured improvement threshold. Bound
  the configured significance level to 0.0001–0.05 inclusive. Report
  statistical support as unverified when fewer than two held-out pairs exist.
- Export only the accepted runtime intervention configuration and measured
  result. Do not rewrite or export checkpoint weights in this slice.
- Advertise `autonomous-optimization` only for the GPT-2 adapter. Keep
  checkpoint export unsupported and do not infer optimizer support from family
  name alone.

## Consequences

The optimizer can verify its selection, holdout, regression, resource, and
rollback mechanics on deterministic local fixtures. Those fixtures do not
establish a pretrained-model quality improvement. A public scientific result
still requires a real checkpoint, a trusted development set, an untouched
independent held-out set, and a reproducible positive outcome.

This path does not yet provide persistent checkpoint editing, quantization,
fine-tuning, broad semantic benchmarks, full Workbench access, or support for
TensorFlow/Keras, JAX/Flax, ONNX Runtime, MLX, or other frameworks.

## Verification

Record the final native optimizer tests, shared schema/runtime parity, MCP
bridge tests, and integrated test commands in the current engineering memo and
[`docs/execution/STATUS.md`](../execution/STATUS.md). The support matrix must
retain the GPT-2 optimizer as partial until a pretrained run is verified.
