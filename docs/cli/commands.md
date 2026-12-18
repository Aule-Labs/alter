# CLI commands

Invoke the executable from the repository root:

```sh
node packages/cli/bin/alter.js <command>
```

All model paths are local. Use `--json` for machine-readable output where supported. Exit code `0` means success; malformed requests exit `2`; engine or backend failures exit nonzero. `Ctrl+C` requests cancellation.

## General

```sh
node packages/cli/bin/alter.js --help
node packages/cli/bin/alter.js --version
node packages/cli/bin/alter.js doctor --json
```

## Inspect models

```sh
node packages/cli/bin/alter.js model inspect <model-path> [--json] [--max-model-bytes <bytes>]
node packages/cli/bin/alter.js model tensors <model-path> [--name <text>] [--layer <n>] [--component attn|mlp] [--dtype <dtype>] [--limit <n>] [--json]
node packages/cli/bin/alter.js model stats <model-path> --tensor <name> [--max-elements <n>] [--seed <n>] [--json]
```

The default model-file cap is 10 GiB for the native engine. Tensor listings default to at most 200 entries. Statistics default to at most 1,000,000 elements and use deterministic-stride sampling for larger tensors.

## Run an experiment

```sh
node packages/cli/bin/alter.js experiment run <model-path> \
  --prompt "The capital of France is" --target-token " Paris" \
  --intervention mlp-channel-ablation --layer 0 --channel 0 \
  --output run.alter.json --json
```

The default objective is target-token probability. `--metric` also accepts `logit-difference`, `cross-entropy`, and `perplexity`. Logit difference uses each example's target token as the positive token and requires one negative token:

```sh
node packages/cli/bin/alter.js experiment run <model-path> \
  --prompt "The capital of France is" --target-token " Paris" \
  --intervention mlp-channel-ablation --layer 0 --channel 0 \
  --metric logit-difference --negative-token " London" --json
```

An evaluation JSON file may specify `metric`, `negativeTokenId` or `negativeTokenText`, and the list of examples. Negative token fields are required only for logit difference. Every target string must encode to exactly one token.

For logit difference, each target token is positive and `negativeTokenId` or `negativeTokenText` names the one-token negative reference; the reported score is `targetLogit - negativeLogit`. Artifacts retain those selected logits, not the full vocabulary logit vector. Cross-entropy uses stable next-token negative log-likelihood. Perplexity is `exp(mean cross-entropy)` over the supplied one-token targets, not full-sequence or corpus perplexity. Results also report `meanProbabilityDelta` and `meanAbsoluteProbabilityDelta` regardless of the primary metric. `relativeChange` is `deltaMean / abs(baselineMean)` and is omitted with a warning when the baseline magnitude is at or below `1e-12`.

Alternatively, pass `--evaluation <file>` with the versioned evaluation object. Supported interventions:

- `mlp-channel-ablation`: zero one MLP intermediate channel.
- `attention-head-ablation`: zero the selected GPT-2 attention head's value projection.
- `layer-contribution-ablation`: remove the selected layer's attention or MLP contribution.
- `activation-scaling`: scale the selected attention or MLP contribution.
- `weight-masking`: set one flattened element of a named rank-2-or-higher weight tensor to a finite value in `[-100, 100]` (default zero), then restore the original in-memory value after the modified forward pass. It never writes model weights to disk.

Example:

```sh
node packages/cli/bin/alter.js experiment run <model-path> \
  --prompt "The capital of France is" --target-token " Paris" \
  --intervention weight-masking --tensor h.0.mlp.c_fc.weight \
  --flat-index 0 --mask-value 0 --json
```

Use `--token-positions <n> [<n> ...]` to restrict an intervention to input positions. The CLI writes artifacts to a new path and refuses to overwrite an existing output.

## Bounded component scan

```sh
node packages/cli/bin/alter.js experiment scan <model-path> \
  --evaluation evaluation.json --component mlp-channel \
  --layer 0 --max-components 8 --output scan.json --json
```

`--component` accepts `mlp-channel`, `attention-head`, or `layer-contribution`. A scan ranks the supplied candidate ablations by their measured effect on the supplied examples. It is not a full circuit-discovery algorithm.

## Verify and compare artifacts

```sh
node packages/cli/bin/alter.js experiment verify run.alter.json --json
node packages/cli/bin/alter.js experiment compare baseline.alter.json modified.alter.json --json
```

Comparison requires artifacts for the same model identifier. It compares recorded objective values; it does not rerun either experiment.

## Resource flags

`experiment run` and `experiment scan` support:

```text
--device cpu|cuda
--max-model-bytes <bytes>
--max-memory <bytes>
--max-gpu-memory <bytes>
--max-context <tokens>
--max-examples <count>
--max-forward-passes <count>
--timeout <seconds>
```

Scan also supports `--max-components`. Engine defaults and enforcement details are described in [engine resource boundaries](../architecture/engine.md#resource-boundaries).
