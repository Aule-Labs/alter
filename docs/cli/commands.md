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

`doctor --json` includes `adapterCapabilities`. This is the explicit native
compatibility matrix: GPT-2 currently has the tested execution/intervention
surface; GPT-NeoX/Pythia, Llama, and unknown architectures are inspection-only
until their adapters are independently verified.

## Inspect models

```sh
node packages/cli/bin/alter.js inspect <model-path> [--json] [--max-model-bytes <bytes>]
```

`inspect` is the Tier 0 metadata-only path. It reads local config, an optional
Safetensors index, and validated Safetensors headers; it does not load tensor
payloads or download a model. Its `ModelReport` includes the recognized family,
architecture dimensions, parameter/tensor counts, support status, and warnings.
Unknown or unverified model families remain inspectable without implying
execution support.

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

## Activation patching

```sh
node packages/cli/bin/alter.js experiment patch <model-path> \
  --reference-prompt "The capital of France is" \
  --comparison-prompt "The capital of Germany is" \
  --target-token " Paris" --metric logit-difference --negative-token " London" \
  --layer 0 --location resid_pre \
  --source-positions 3 --destination-positions 3 \
  --output activation-patch.json --json
```

Supported locations are `resid_pre`, `resid_post`, `attn_out`, `mlp_out`, and
`mlp_intermediate`. The command captures the reference activation, evaluates
the comparison prompt, patches only the explicitly aligned destination
positions, and evaluates the patched prompt. It reports raw values and
normalized recovery when the reference/comparison denominator is non-zero.
There is no implicit token alignment and no model-file mutation. The result is
a versioned JSON measurement; it is not an `experiment.alter` artifact and is
not accepted by `experiment verify`.

## Bounded component scan

```sh
node packages/cli/bin/alter.js experiment scan <model-path> \
  --evaluation evaluation.json --component mlp-channel \
  --layer 0 --max-components 8 --output scan.json --json
```

`--component` accepts `mlp-channel`, `attention-head`, or `layer-contribution`. A scan ranks the supplied candidate ablations by their measured effect on the supplied examples. It is not a full circuit-discovery algorithm.

## Dataset experiments

```sh
node packages/cli/bin/alter.js experiment dataset <model-path> \
  --dataset examples.jsonl \
  --intervention attention-head-ablation --layer 0 --head 0 \
  --metric logit-difference --bootstrap-samples 1000 --seed 17 \
  --output dataset-result.json --json
```

Each JSONL row contains `id`, `prompt`, and `target`, with optional
`alternative`, `referencePrompt`, and `metadata`. Rows run as independent
bounded experiments. The result retains completed rows, failed rows, counts,
mean/median effects, dispersion, and an optional deterministic bootstrap
interval. Aggregate values use completed rows only and state that limitation;
failed rows are never silently discarded.

## Verify and compare artifacts

```sh
node packages/cli/bin/alter.js experiment verify run.alter.json --json
node packages/cli/bin/alter.js experiment compare baseline.alter.json modified.alter.json --json
```

Comparison requires artifacts for the same model identifier. It compares recorded objective values; it does not rerun either experiment.

## Resource flags

`experiment run`, `experiment dataset`, and `experiment scan` support:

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
