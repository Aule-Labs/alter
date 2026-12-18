# Activation patching execution record

Date: 2026-12-18

The new native CLI path was exercised against the explicitly downloaded local
`openai-community/gpt2` checkpoint:

```text
node packages/cli/bin/alter.js experiment patch <model> \
  --reference-prompt "The capital of France is" \
  --comparison-prompt "The capital of Germany is" \
  --target-token " Paris" --metric logit-difference --negative-token " London" \
  --layer 0 --location resid_pre --source-positions 3 --destination-positions 3 \
  --device cpu --json
```

Observed result:

- Status: `completed`.
- Reference logit difference: `2.7228546142578125`.
- Comparison logit difference: `-0.24752044677734375`.
- Patched logit difference: `2.7228546142578125`.
- Patched change from comparison: `2.9703750610351562`.
- Normalized recovery: `1.0`.
- Elapsed time: `3035.379 ms`.
- The emitted JSON was validated by `validateActivationPatchResult` from
  `@alter/shared`; result: `valid: true`.

The result demonstrates the path, not a general mechanism claim. Source and
destination positions were explicit and the model remained local; no weights
were written.
