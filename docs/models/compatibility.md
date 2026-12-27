# Model compatibility

Alter separates metadata inspection, fixture-level adapter checks, and model
execution. Passing Safetensors validation or recognizing a `model_type` does
not mean a checkpoint can run experiments.

1. **Inspection compatibility** validates Safetensors metadata, tensor shapes,
   byte ranges, and bounded statistics without loading a framework.
2. **Fixture parity** compares a local family loader and canonical hook mapping
   with a small deterministic Transformers reference.
3. **Native execution compatibility** requires a supported runtime adapter,
   local tokenizer, and validated model layout. Fixture parity alone does not
   enable this path.

## Tier 0 metadata report

`ModelSpec` and `ModelReport` v1.0 describe config-derived model dimensions and
header-derived tensor counts and storage. The browser reader is exported as
`inspectModelMetadata` and `inspectRemoteModelMetadata` from `@alter/webgpu`;
the Python reader is `alter_engine.inspect_model_metadata` and
`alter_engine.inspect_remote_model_metadata`. Local inspection requires
`config.json`. A sharded checkpoint requires `model.safetensors.index.json`.

The remote readers fetch config and index JSON under a byte cap, then read
only the 8-byte prefix and Safetensors JSON header from each shard with HTTP
Range requests. They reject servers that return a full weight file instead of
the requested byte range. File digests label their scope: config JSON,
complete index JSON, or Safetensors prefix plus header. They do not hash
weights.

The report exposes `layerCount` and attention query/KV heads plus head
dimension. It counts each validated tensor descriptor once. An unknown
`model_type` is retained in `ModelSpec.modelType`, maps to `familyId: "unknown"`,
and yields `supportStatus: "not-yet-supported"` with a warning. Recognizing a
known family does not enable execution. GPT-2 has the full documented native
path; Llama has a narrower CPU-only experiment path with fixture-level
evidence.

## Current evidence-backed matrix

The versioned machine-readable snapshot is
[`framework-support-matrix.v1.json`](framework-support-matrix.v1.json). It
includes explicit unsupported entries for TensorFlow/Keras, JAX/Flax, ONNX
Runtime, and MLX. That list is the current target set from the product plan,
not a claim that those frameworks have been implemented.

| Architecture | Safetensors inspection | Fixture loader and canonical hooks | Native baseline inference | Native metrics and interventions | Evidence status |
| --- | --- | --- | --- | --- | --- |
| GPT-2-compatible | Implemented | Existing GPT-2 adapter and deterministic fixture coverage | Implemented for the documented native path | Full documented GPT-2 intervention set | CPU checkpoint and bounded-operation evidence is in [the GPT-2 verification record](../execution/e2e-huggingface-gpt2.md). Native execution is CPU-only by decision. |
| Llama | Implemented when files pass inspection | Deterministic synthetic fixture parity passed | Partial: tiny-fixture CPU baseline only | Partial: MLP channel ablation, attention/MLP output scaling or ablation, reversible one-element weight mask | Tiny local Transformers fixture test passed. Pretrained checkpoint parity, pretrained tokenizer behavior, and quality improvement are unverified. |
| Mistral | Implemented when files pass inspection | Deterministic synthetic fixture parity passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| Qwen2 dense | Implemented when files pass inspection | Two deterministic synthetic GQA/RoPE fixture cases passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| GPT-NeoX / Pythia | Implemented when files pass inspection | Deterministic synthetic fixture parity passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| Mixtral, Qwen2-MoE, other, or unknown | Implemented when files pass inspection | No tested family fixture | Unsupported | Unsupported | Inspection only. |

The runtime adapter registry is intentionally conservative. It advertises
native execution for GPT-2 and a limited fixture-verified Llama path. A
separate loader/hook fixture harness checks canonical mappings for GPT-2,
Llama, Mistral, Qwen2, and GPT-NeoX/Pythia against deterministic tiny
Transformers fixtures. Parity alone does not enable pretrained inference,
metrics, activation capture, or interventions. `alter doctor --json` reports
the runtime capability records used by the native engine.
The runtime registry is in `packages/engine/src/alter_engine/adapters.py`;
fixture adapters are in `packages/engine/src/alter_engine/family_adapters.py`.
The fixture path accepts local files only, disables model-supplied code, and
does not download weights.

## GPT-2 execution boundary

The native GPT-2 path uses local model and tokenizer files, disables model-supplied code, and targets GPT-2 `transformer.h` blocks with fused Q/K/V attention projections. It provides target-token probability, logit difference, cross-entropy, and perplexity measurements; MLP channel, attention-head, layer-contribution, activation-scaling, and reversible weight-mask interventions; and explicitly located activation capture and patching. These operations are GPT-2-specific and do not become generic transformer operations when another family passes fixture parity. Patch results are measurements; they do not modify or export a checkpoint. The manifest fingerprint describes configuration and tensor layout, not a cryptographic digest of every weight byte.

## Llama execution boundary

The Llama path is CPU-only and has only been exercised with a tiny local
random-weight Transformers fixture. It supports next-token metrics,
MLP-channel ablation, attention/MLP output ablation or scaling, and reversible
one-element weight masking. Activation capture, patching, attention-head
ablation, and component scans remain unsupported for Llama. These fixture tests
do not establish pretrained checkpoint parity or a quality improvement.

## What the fixture checks mean

The suite builds small deterministic reference models with pinned Transformers
code and compares the local loader with those references. Passing establishes
parity only for the tested tiny configuration, dtype, prompt, and module
layout. The tested cases cover GPT-2, Llama with and without attention bias,
Mistral, Qwen2 grouped-query attention with two RoPE settings, and GPT-NeoX.
The verifier compares logits and canonical hooks at a maximum absolute
tolerance of `1e-6`; top-five token sets must agree at each output position.
Inputs are bounded to batch size 1 and 128 tokens, with separate memory caps
for hook and attention captures. See the [family adapter interface](family-adapter-interface.md)
and [native fixture verification record](../execution/native-family-adapter-verification.md).

## GPT-2 boundaries

The native loader uses local files only, disables model-supplied code, and
requires a local Hugging Face tokenizer. Interventions target GPT-2's
`transformer.h` blocks and its fused Q/K/V attention projection. They are not
generic transformer operations. Activation capture and patching use explicit
locations (`resid_pre`, `resid_post`, `attn_out`, `mlp_out`, and
`mlp_intermediate`) with explicit token positions and bounded detached CPU
captures. The CLI patch result is a versioned JSON measurement, not a changed
model checkpoint.

The manifest fingerprint identifies configuration and tensor layout, not a
cryptographic hash of every weight byte. For reproducible pretrained runs,
record the model revision and an independently computed file hash alongside
the Alter artifact.

## Autonomous optimizer boundary

The native optimizer is currently exposed only for GPT-2-compatible CPU
checkpoints with local tokenizer files. It generates bounded candidates from
MLP-channel ablation, attention-head ablation, layer-contribution ablation,
and activation scaling. Its optimization metrics are target-token probability,
logit difference, and cross-entropy. Sequence accuracy, sequence NLL,
calibration, perplexity, other families, quantization, and fine-tuning are not
optimization objectives. The separate `alter model evaluate` command reports
sequence negative log-likelihood, perplexity, greedy exact match, and
multiple-choice accuracy, ECE, and Brier score for bounded user-supplied local
examples. It is not connected to the autonomous optimizer and has not been
used for an independent pretrained benchmark claim. Native export is available
through `experiment export-checkpoint`, inline `--export-checkpoint`, and MCP's
`alter_export_optimized_checkpoint` tool. The exporter accepts only an
accepted GPT-2 result, preserves the source, reloads the new Safetensors
checkpoint, and writes a versioned history sidecar whose request/result digests
bind the exact input files. The CLI can restore the exact original checkpoint
to a new directory after verifying its history chain; it cannot remove one
intervention and re-evaluate the shortened stack.

The optimizer uses development data for selection and one reserved held-out
objective/regression gate for the final cumulative proposal. It verifies JCS
hashes of each supplied evaluation payload and rejects exact semantic row
overlap across development and held-out sets. These checks do not prove that a
dataset is trustworthy or that its source/split is independent; those remain
caller-attested. The statistical test also depends on its documented paired
sampling assumptions. The resulting intervention configuration and numeric
evidence can be rerun, but the checkpoint files remain unchanged.

One pinned pretrained GPT-2 run passed the configured held-out
correct-answer-marker probability gate on 80 WinoGrande examples. The mean
rose from `0.0115215455` to `0.0202296320` (`+0.0087080865`), with one-sided
`p = 0.0002440810` and lower bound `+0.0056169138`; the 18-example ARC
regression set passed. The same sample reran with identical selected edits and
checkpoint hashes. A separate multiple-choice check found no accuracy change:
50/80 WinoGrande and 4/18 ARC answers were correct both before and after. The
gate was set to `+0.001` after a pilot, so protocol-locked replication remains
needed. The narrow probability improvement does not establish a gain in task
accuracy or general capability. Two earlier 30-example tasks and a 48-example
pilot at `+0.01` were rejected, and another 48-example `+0.001` run missed the
statistical gate. See the
[public evaluation bundle](../research/experiments/2026-12-26-gpt2-public-evaluation/README.md),
[ADR 0006](../decisions/ADR-0006-bounded-gpt2-optimizer.md) and the
[optimizer implementation record](../execution/STATUS.md).

## Native execution boundary

The native capability report in `packages/engine/src/alter_engine/adapters.py`
controls advertised operations. It enables the full tested native operation
set for GPT-2 and a narrower CPU-only set for Llama. Other fixture adapters are
not enabled for experiment execution. Closed/API-only model adapters and cloud
inference are not implemented. Native GPU execution is disabled. The Workbench
has a bounded GPT-2 CPU baseline/residual-scale comparison, capped at 128
tokens and a 1 GiB browser CPU allocation estimate; it does not run the native
optimizer or export GPT-2 checkpoints. Browser Dense v1 remains on WebGPU with
a 512 MiB Alter-owned buffer cap.

## Future pretrained family execution

Expand Llama beyond its current limited fixture-only path, and enable Mistral,
Qwen2, and GPT-NeoX/Pythia for native experiments only after each architecture
has:

- pretrained-checkpoint parity against an independent Transformers calculation;
- tested local tokenizer behavior;
- explicitly supported native metrics and hook locations;
- component enumeration tests;
- intervention restoration and no-op tests;
- resource and unsupported-layout checks; and
- a documented hardware and numerical verification record.

Until those checks exist, the correct user-facing behavior is an explicit
inspection-only result rather than a guessed module mapping.

The versioned support matrix contract is described in
[ADR 0005](../decisions/ADR-0005-versioned-framework-support-matrix.md). The
current implementation uses the PyTorch/Transformers native stack only; other
major frameworks remain unimplemented and must not be inferred from this
family table.
