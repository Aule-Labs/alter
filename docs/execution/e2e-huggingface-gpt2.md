# End-to-end Hugging Face checkpoint test

Date: 2026-12-18

## Checkpoint

- Source: [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
- Revision: `ca2fb2126851846203760056ed55b201030ee9d5`
- Local test directory: `C:\Users\Rangan Balaji\AppData\Local\Temp\alter-e2e-hf-gpt2-ca2fb2`
- `model.safetensors` size: 548,105,171 bytes
- SHA-256: `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`

The checkpoint and tokenizer files were downloaded outside the repository. No model files were committed.

## Commands and observed results

```text
node packages/cli/bin/alter.js model inspect <test-directory> --json
```

- `format`: `safetensors`
- `architecture`: `gpt2`
- `parameterCount`: `137022720`
- `tensorCount`: `160`
- manifest fingerprint: `manifest-sha256:d882ee859c7e1931d17237849bccb8c0ac4892aa8d1dee715ceebbad1a5d0397`

```text
node packages/cli/bin/alter.js model tensors <test-directory> --limit 200 --json
```

- Returned `160` tensor descriptors (the complete checkpoint tensor map).
- Descriptors included names, shapes, dtype, element counts, byte lengths, layer, and component metadata.

```text
node packages/cli/bin/alter.js model stats <test-directory> --tensor h.0.mlp.c_fc.weight --max-elements 1000000 --json
```

- Tensor shape: `[768, 3072]`, dtype `F32`, element count `2359296`.
- Sampled elements: `786432`; finite: `786432`; non-finite: `0`.
- Mean: `-0.0006412377281011382`; standard deviation: `0.14024191184991794`.

```text
node packages/cli/bin/alter.js experiment run <test-directory> \
  --prompt "The capital of France is" \
  --target-token " Paris" \
  --intervention weight-masking \
  --tensor h.0.mlp.c_fc.weight \
  --flat-index 0 \
  --mask-value 0 \
  --metric logit-difference \
  --negative-token " London" \
  --device cpu \
  --output <test-directory>\\e2e-weight-mask.alter.json \
  --json
```

- Status: `completed`.
- Backend: `pytorch-cpu`.
- Forward passes: `2`.
- Elapsed engine time: `13326.163 ms`.
- Baseline logit difference: `2.7228546142578125`.
- Modified logit difference: `2.7230606079101562`.
- Delta: `0.00020599365234375`.
- Target token resolved to ID `6342` (` Paris`); negative token resolved to ID `3576` (` London`).
- Artifact warnings: none.

```text
node packages/cli/bin/alter.js experiment verify \
  <test-directory>\\e2e-weight-mask.alter.json --json
```

Observed result: `valid: true`, artifact ID `5eae7ecb-e20b-42d6-bf85-411e002c2da8.alter`.

## Verdict

The end-to-end path works for this local GPT-2 Safetensors checkpoint: Alter inspected the file, mapped all 160 tensors, read real weight values, applied a bounded weight mask, ran baseline and modified CPU inference, wrote an artifact, and independently verified that artifact. This test does not claim that every architecture is supported; the native execution backend currently targets GPT-2-compatible causal language models.
