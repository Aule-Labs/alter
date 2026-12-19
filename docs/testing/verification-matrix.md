# Verification matrix

Statuses are evidence levels, not marketing claims.

| Capability | Implemented | Synthetically verified | Reference verified | Pretrained checkpoint verified | Hardware verified | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Safetensors inspection and tensor mapping | Yes | Yes | N/A | Yes (GPT-2 checkpoint) | N/A | PRETRAINED CHECKPOINT VERIFIED |
| Tensor statistics | Yes | Yes | N/A | Yes (GPT-2 checkpoint) | N/A | PRETRAINED CHECKPOINT VERIFIED |
| GPT-2 baseline next-token metrics | Yes | Yes | Yes (direct HF/PyTorch fixture) | Yes (CPU smoke run) | CPU only | REFERENCE VERIFIED |
| MLP-channel ablation | Yes | Yes | Yes (fixture semantics) | Yes (CPU smoke run) | CPU only | REFERENCE VERIFIED |
| Attention-head ablation | Yes | Yes | Yes (independent HF/PyTorch parity for layer-0/head-0) | Yes (layer-0 real GPT-2 scan) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Layer contribution ablation | Yes | Yes | Fixture operation coverage | Not independently verified on pretrained checkpoint in this matrix | CPU only | SYNTHETICALLY VERIFIED |
| Activation scaling | Yes | Yes | Yes (no-op and fixture semantics) | Not independently verified on pretrained checkpoint in this matrix | CPU only | REFERENCE VERIFIED |
| Reversible weight masking | Yes | Yes | Yes (independent fixture checks) | Yes (CPU GPT-2 run) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Bounded component scan | Yes | Yes | Contract/integration coverage | Yes (GPT-2 layer-0 scan, 192/192 cells, 96 examples) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Activation capture | Yes | Yes | Hook/location tests | Yes (used by real CPU patch path) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Activation patching | Yes | Yes | Explicit alignment/session tests | Yes (real GPT-2 CPU recovery run) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| JSONL dataset experiments | Yes | Yes | No independent reference run; aggregate/failure/bootstrap and shared result-contract tests | Yes (two-row GPT-2 CPU smoke run) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Artifact schema and consistency validation | Yes | Yes | Cross-language contract tests | N/A | N/A | REFERENCE VERIFIED |
| Browser Safetensors inspection | Yes | Yes | Browser tests | Not equivalent to native inference | WebGPU hardware not tested here | SYNTHETICALLY VERIFIED |
| Browser transformer interventions | No | No | No | No | No | UNSUPPORTED |
| CUDA numerical parity | Not claimed | No | No | No | No | NOT VERIFIED |
| GPT-NeoX/Pythia execution | No | No | No | No | No | UNSUPPORTED |
| Llama-family execution | No | No | No | No | No | UNSUPPORTED |

The matrix deliberately distinguishes inspection compatibility from native
execution compatibility. A capability marked `SYNTHETICALLY VERIFIED`
must not be described as pretrained or hardware verified.

The completed scan is exploratory: 72 IOI-style prompts and 24 explicit-name
selection controls; 12 layer-0 heads; 2,304 forward passes; 0 missing cells.
For the IOI-style task, target identity and whether the target or alternative
is introduced first are counterbalanced within each template. The control is a
positive explicit-name task, not a matched neutral-context control. See
`research/001-name-prediction/limitations.md` before interpreting the effects.
