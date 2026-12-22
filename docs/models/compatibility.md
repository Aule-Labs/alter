# Model compatibility

Alter has two separate compatibility layers:

1. **Inspection compatibility** validates local Safetensors metadata, tensor
   shapes, byte ranges, and bounded statistics without loading a framework.
2. **Native execution compatibility** requires an explicit architecture
   adapter, a local tokenizer, and the tested module layout. A valid
   Safetensors file is not evidence that native inference or interventions are
   supported.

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

| Architecture | Inspection | Baseline native inference | Activation capture | Interventions | Evidence status |
| --- | --- | --- | --- | --- | --- |
| GPT-2-compatible | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED for bounded explicit residual/attention/MLP locations | IMPLEMENTED: MLP channel, attention head, layer contribution, activation scaling, reversible weight masking, and explicit activation patching | PRETRAINED CHECKPOINT VERIFIED on CPU for bounded runs; CUDA and browser transformer execution NOT VERIFIED |
| GPT-NeoX / Pythia | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | Synthetic Transformers fixture loader/hook parity only; no pretrained execution or native experiments |
| Llama family | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | Synthetic Transformers fixture loader/hook parity only; no pretrained execution or native experiments |
| Mistral family | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | Synthetic Transformers fixture loader/hook parity only; no pretrained execution or native experiments |
| Qwen2 family | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | Synthetic Transformers fixture loader/hook parity only; no pretrained execution or native experiments |
| Other / unknown | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | Inspection-only compatibility |

The runtime adapter registry is intentionally conservative. It advertises
native execution only for GPT-2-compatible models. A separate loader/hook
fixture harness checks canonical mappings for GPT-2, Llama, Mistral, Qwen2,
and GPT-NeoX/Pythia against deterministic tiny Transformers fixtures. That
fixture parity does not enable pretrained inference, metrics, activation
capture, or interventions for those four additional families. `alter doctor --json`
reports the runtime capability records used by the native engine.
The runtime registry is in `packages/engine/src/alter_engine/adapters.py`;
fixture adapters are in `packages/engine/src/alter_engine/family_adapters.py`.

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

## Deferred pretrained family execution

Llama, Mistral, Qwen2, and GPT-NeoX/Pythia should be enabled for native
experiments only after each architecture has:

- an explicit module/layout adapter;
- baseline parity against an independent Transformers calculation;
- component enumeration tests;
- intervention restoration and no-op tests;
- resource and unsupported-layout checks; and
- a documented pretrained or synthetic verification record.

Until those checks exist, the correct user-facing behavior is an explicit
inspection-only result rather than a guessed module mapping.
