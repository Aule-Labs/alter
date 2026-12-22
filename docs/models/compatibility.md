# Model compatibility

Alter separates metadata inspection, fixture-level adapter checks, and model
execution. Passing Safetensors validation or recognizing a `model_type` does
not mean a checkpoint can run experiments.

1. **Inspection compatibility** validates Safetensors metadata, tensor shapes,
   byte ranges, and bounded statistics without loading a framework.
2. **Fixture parity** compares a local family loader and canonical hook mapping
   with a small deterministic Transformers reference.
3. **Native execution compatibility** requires a supported runtime adapter,
   local tokenizer, and verified model layout. Fixture parity alone does not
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
known family does not enable execution; only the GPT-2 path has a supported
native adapter in this revision.

## Current evidence-backed matrix

| Architecture | Safetensors inspection | Fixture loader and canonical hooks | Native baseline inference | Native metrics and interventions | Evidence status |
| --- | --- | --- | --- | --- | --- |
| GPT-2-compatible | Implemented | Existing GPT-2 adapter and deterministic fixture coverage | Implemented for the documented native path | Implemented within the GPT-2 hook boundary | CPU checkpoint and bounded-operation evidence is in [the GPT-2 verification record](../execution/e2e-huggingface-gpt2.md). CUDA parity is unverified; MPS evidence is one tiny fixture. |
| Llama | Implemented when files pass inspection | Deterministic synthetic fixture parity passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| Mistral | Implemented when files pass inspection | Deterministic synthetic fixture parity passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| Qwen2 dense | Implemented when files pass inspection | Two deterministic synthetic GQA/RoPE fixture cases passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| GPT-NeoX / Pythia | Implemented when files pass inspection | Deterministic synthetic fixture parity passed | Unsupported | Unsupported | No pretrained-checkpoint parity or native experiment support. |
| Mixtral, Qwen2-MoE, other, or unknown | Implemented when files pass inspection | No verified family fixture | Unsupported | Unsupported | Inspection only. |

The runtime adapter registry is intentionally conservative. It advertises
native execution only for GPT-2-compatible models. A separate loader/hook
fixture harness checks canonical mappings for GPT-2, Llama, Mistral, Qwen2,
and GPT-NeoX/Pythia against deterministic tiny Transformers fixtures. That
fixture parity does not enable pretrained inference, metrics, activation
capture, or interventions for those four additional families. `alter doctor --json`
reports the runtime capability records used by the native engine.
The runtime registry is in `packages/engine/src/alter_engine/adapters.py`;
fixture adapters are in `packages/engine/src/alter_engine/family_adapters.py`.
The fixture path accepts local files only, disables model-supplied code, and
does not download weights.

## GPT-2 execution boundary

The native GPT-2 path uses local model and tokenizer files, disables model-supplied code, and targets GPT-2 `transformer.h` blocks with fused Q/K/V attention projections. It provides target-token probability, logit difference, cross-entropy, and perplexity measurements; MLP channel, attention-head, layer-contribution, activation-scaling, and reversible weight-mask interventions; and explicitly located activation capture and patching. These operations are GPT-2-specific and do not become generic transformer operations when another family passes fixture parity. Patch results are measurements; they do not modify or export a checkpoint. The manifest fingerprint describes configuration and tensor layout, not a cryptographic digest of every weight byte.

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

## Native execution boundary

The native capability report in `packages/engine/src/alter_engine/adapters.py`
controls advertised operations. It enables native inference and experiments
only for GPT-2-compatible models. The fixture harness is not wired into the
native experiment runner and does not change that boundary. Closed/API-only
model adapters and cloud inference are not implemented.

## Future pretrained family execution

Enable Llama, Mistral, Qwen2, and GPT-NeoX/Pythia for native experiments only
after each architecture has:

- pretrained-checkpoint parity against an independent Transformers calculation;
- verified local tokenizer behavior;
- explicitly supported native metrics and hook locations;
- component enumeration tests;
- intervention restoration and no-op tests;
- resource and unsupported-layout checks; and
- a documented hardware and numerical verification record.

Until those checks exist, the correct user-facing behavior is an explicit
inspection-only result rather than a guessed module mapping.
