# Dataset experiment execution record

Date: 2026-12-18

The new JSONL dataset command was run against the explicitly supplied local
GPT-2 checkpoint with two generated name-preference rows:

```text
node packages/cli/bin/alter.js experiment dataset <model> \
  --dataset <two-row-jsonl> \
  --intervention attention-head-ablation --layer 0 --head 0 \
  --metric logit-difference --bootstrap-samples 25 --seed 17 \
  --max-examples 2 --json
```

Observed result:

- Status: `completed`; `2/2` rows completed; `0` failed.
- Baseline mean/median: `3.818431854248047`.
- Modified mean/median: `3.578052520751953`.
- Mean and median delta: `-0.24037933349609375`.
- Population standard deviation of paired deltas: `0.04145050048828125`.
- Deterministic bootstrap interval (25 samples, seed 17):
  `[-0.281829833984375, -0.198928833984375]`.
- Elapsed time: `3712.702 ms`.

This is a two-row smoke execution, not a statistical claim about GPT-2.
