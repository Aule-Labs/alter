# Numerical validation

This document describes the evidence required before treating an Alter
measurement as scientifically meaningful. A schema-valid artifact is not
by itself evidence that the numerical calculation is correct.

## Reference method

The native runner is validated against a direct Hugging Face/PyTorch
forward pass on the same local checkpoint and tokenized input. The
reference calculation must independently compute the final-position
logits, `softmax` probability, `log_softmax` cross-entropy, and any
positive-minus-negative logit difference. It must not call Alter's metric
helpers.

The mandatory offline fixture is a deterministic, one-layer GPT-2-
compatible checkpoint created by the native test fixture. A direct
pretrained comparison is additional evidence and must name the checkpoint
revision and file digest; it must never download weights implicitly.

## Semantics checked

- Causal next-token measurements use the logits at the final input-token
  position. The supplied target is a single next token.
- Target text is encoded with special tokens disabled and must encode to
  exactly one token. Leading spaces are meaningful for GPT-2 tokenizers.
- Target-token probability is `softmax(logits)[target]`.
- Cross-entropy is `-log_softmax(logits)[target]`.
- Logit difference is `logits[target] - logits[negative]`.
- Token-level perplexity is `exp(mean cross-entropy)` over supplied
  one-token examples, not corpus or full-sequence perplexity.
- All reference and intervention evaluations use `eval()` and inference
  mode; dropout must not participate.

## Tolerances

The fixture and reference tests use `rtol=1e-6` and `atol=1e-7` for
float32 logits and derived scalar measurements. These bounds are tighter
than the expected accumulation error for the tiny CPU fixture while still
allowing conversion to float64 for stable probability calculations.

## Current evidence

The native regression suite covers metric identities, token-count
validation, a real independent Hugging Face forward comparison, no-op
activation scaling, intervention component bounds, weight restoration,
and artifact validation. The exact command and result are recorded in
`docs/execution/TEST-RESULTS.md` and the current verification matrix.

These tests establish implementation parity for the tested GPT-2 layout;
they do not establish correctness for other architectures, CUDA kernels,
or arbitrary Transformers versions.

## Open questions

Padding with batch size greater than one, mixed precision, CUDA parity,
and architecture-specific reference calculations require separate tests.
They must remain `NOT VERIFIED` until executed on the relevant backend.
