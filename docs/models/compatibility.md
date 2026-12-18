# Model compatibility

Alter has two separate compatibility layers:

1. **Inspection compatibility** validates local Safetensors metadata, tensor
   shapes, byte ranges, and bounded statistics without loading a framework.
2. **Native execution compatibility** requires an explicit architecture
   adapter, a local tokenizer, and the tested module layout. A valid
   Safetensors file is not evidence that native inference or interventions are
   supported.

## Current evidence-backed matrix

| Architecture | Inspection | Baseline native inference | Activation capture | Interventions | Evidence status |
| --- | --- | --- | --- | --- | --- |
| GPT-2-compatible | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED for bounded explicit residual/attention/MLP locations | IMPLEMENTED: MLP channel, attention head, layer contribution, activation scaling, reversible weight masking, and explicit activation patching | PRETRAINED CHECKPOINT VERIFIED on CPU for bounded runs; CUDA and browser transformer execution NOT VERIFIED |
| GPT-NeoX / Pythia | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | NOT VERIFIED; no native adapter is registered |
| Llama family | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | NOT VERIFIED; no native adapter is registered |
| Other / unknown | IMPLEMENTED when the Safetensors files are valid | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | Inspection-only compatibility |

The adapter registry is intentionally conservative. It recognizes common
architecture labels for reporting, but recognition never enables execution.
`alter doctor --json` reports the same capability records used by the native
engine. The current implementation is in
`packages/engine/src/alter_engine/adapters.py`.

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

## Deferred adapter work

GPT-NeoX/Pythia and Llama should be added only after each architecture has:

- an explicit module/layout adapter;
- baseline parity against an independent Transformers calculation;
- component enumeration tests;
- intervention restoration and no-op tests;
- resource and unsupported-layout checks; and
- a documented pretrained or synthetic verification record.

Until those checks exist, the correct user-facing behavior is an explicit
inspection-only result rather than a guessed module mapping.
