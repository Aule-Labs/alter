# Reproducibility

Alter separates four kinds of evidence:

1. **Schema validation** checks that JSON has the versioned shape and
   permitted values.
2. **Artifact consistency validation** checks that baseline/modified
   examples, aggregates, metric fields, intervention fields, and resource
   budgets agree with one another.
3. **Integrity verification** checks model fingerprints and artifact
   identity where those fields are available; it does not rerun inference.
4. **Numerical reproduction** reruns the same local model, tokenizer,
   evaluation, intervention, device, and dependency versions and compares
   measurements within an explicit tolerance.

Only the fourth category is a numerical reproduction. Passing the first
three is necessary but insufficient.

## What artifacts retain today

Version 1 artifacts retain the model identifier and optional manifest
fingerprint, architecture, backend, evaluation examples and metric,
intervention configuration, resource budget, baseline and modified
measurements, captures, elapsed time, warnings, and limitations. They do
not export local filesystem paths or credentials.

Activation patching currently emits a separate versioned JSON measurement with
reference, comparison, patched rows, explicit source/destination positions,
raw metric values, and normalized recovery when defined. It deliberately is
not accepted as a conventional `experiment.alter` artifact because reference
and comparison prompts do not fit the older baseline/modified example shape.

## Known metadata gaps

Version 1 does not yet retain a complete tokenizer digest, runtime package
lock, device dtype, deterministic-algorithm setting, or a first-class
random-seed field. When any of these affect a result, the reproduction
record must document them alongside the artifact until a compatible schema
extension is implemented. Adding fields requires a versioned, backward-
compatible contract change and cross-language tests.

## Reproduction checklist

- Keep the model and tokenizer local and identify the exact revision and
  SHA-256 when available.
- Use an explicit evaluation file or record the exact prompt and one-token
  target strings, including leading whitespace.
- Record metric, negative token for logit difference, intervention, layer,
  component, token positions, and resource limits.
- Record device, dtype, Python/Transformers/PyTorch versions, and seeds.
- Verify the artifact before interpreting it, then rerun the numerical
  calculation independently.
- Report failed, skipped, or unsupported examples instead of dropping
  them silently.
