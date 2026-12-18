# Research case study execution record

Date: 2026-12-18

Commands executed from the repository root:

```text
node research/001-name-prediction/scripts/generate_dataset.mjs --output <temp>\\alter-name-preference.jsonl
node research/001-name-prediction/scripts/run_attention_scan.mjs --model <explicit local GPT-2 directory> --dataset <temp>\\alter-name-preference.jsonl --layer 0 --max-components 2 --output <temp>\\alter-name-preference-scan.json
```

Observed:

- Dataset generator: 36 records, 3 templates, 6 unordered name pairs, both
  role orders.
- Checkpoint: pinned `openai-community/gpt2`, Safetensors SHA-256
  `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
- Runner: 4 negative-token groups, 9 examples per group, 2 layer-0 attention
  heads per group, 8 completed candidate cells, no warnings.
- Native engine: CPU, `logit-difference`, all scan cells completed.
- Visualization renderer: generated an 8-cell signed SVG from the raw scan;
  no missing cells were converted to zero.
- Independent Hugging Face reference parity for one prompt/head matched Alter
  exactly in float32 output: baseline logit difference `3.3051376342773438`,
  modified `3.0233078002929688`, delta `-0.281829833984375`.

Exact signed effects and limitations are recorded in
`research/001-name-prediction/results/real-gpt2-layer0-summary.md`. This is an
exploratory educational case study, not a full IOI reproduction or a claim of
unique circuit discovery.
