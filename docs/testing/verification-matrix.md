# Verification matrix

Statuses are evidence levels, not marketing claims.

| Capability | Implemented | Synthetically verified | Reference verified | Pretrained checkpoint verified | Hardware verified | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Safetensors inspection and tensor mapping | Yes | Yes | N/A | Yes (GPT-2 checkpoint) | N/A | PRETRAINED CHECKPOINT VERIFIED |
| Tensor statistics | Yes | Yes | N/A | Yes (GPT-2 checkpoint) | N/A | PRETRAINED CHECKPOINT VERIFIED |
| GPT-2 baseline next-token metrics | Yes | Yes | Yes (direct HF/PyTorch fixture) | Yes (CPU smoke run) | CPU only | REFERENCE VERIFIED |
| Native local JSON-lines runner | Yes | Yes | Yes (local runner fixture; no socket connection) | N/A | CPU protocol run | REFERENCE VERIFIED |
| GPT-2 MPS baseline smoke | Yes | Yes | No | No (deterministic fixture only) | MPS on current host | SYNTHETICALLY VERIFIED |
| MLP-channel ablation | Yes | Yes | Yes (fixture semantics) | Yes (CPU smoke run) | CPU only | REFERENCE VERIFIED |
| Attention-head ablation | Yes | Yes | Yes (independent HF/PyTorch parity for layer-0/head-0) | Yes (layer-0 real GPT-2 scan) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Layer contribution ablation | Yes | Yes | Fixture operation coverage | Not independently verified on pretrained checkpoint in this matrix | CPU only | SYNTHETICALLY VERIFIED |
| Activation scaling | Yes | Yes | Yes (no-op and fixture semantics) | Not independently verified on pretrained checkpoint in this matrix | CPU only | REFERENCE VERIFIED |
| Reversible weight masking | Yes | Yes | Yes (independent fixture checks) | Yes (CPU GPT-2 run) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Bounded component scan | Yes | Yes | Contract/integration coverage | Yes (GPT-2 layer-0 scan, 192/192 cells, 96 examples) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Activation capture | Yes | Yes | Hook/location tests | Yes (used by real CPU patch path) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Activation patching | Yes | Yes | Explicit alignment/session tests | Yes (real GPT-2 CPU recovery run) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| GPT-2 family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | SYNTHETICALLY VERIFIED |
| Llama family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | SYNTHETICALLY VERIFIED |
| Mistral family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | SYNTHETICALLY VERIFIED |
| Qwen2 family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | SYNTHETICALLY VERIFIED |
| GPT-NeoX/Pythia family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | SYNTHETICALLY VERIFIED |
| JSONL dataset experiments | Yes | Yes | No independent reference run; aggregate/failure/bootstrap and shared result-contract tests | Yes (two-row GPT-2 CPU smoke run) | CPU only | PRETRAINED CHECKPOINT VERIFIED |
| Artifact schema and consistency validation | Yes | Yes | Cross-language contract tests | N/A | N/A | REFERENCE VERIFIED |
| Browser Safetensors inspection | Yes | Yes | Browser tests | Not equivalent to native inference | WebGPU hardware not tested here | SYNTHETICALLY VERIFIED |
| Browser transformer interventions | No | No | No | No | No | UNSUPPORTED |
| CUDA numerical parity | Not claimed | No | No | No | No | NOT VERIFIED |
| Llama/Mistral/Qwen2/GPT-NeoX experiment execution | No | No | No | No | No | UNSUPPORTED |
| MLX native execution | No | No | No | No | No | UNSUPPORTED |

The matrix deliberately distinguishes inspection compatibility from native
execution compatibility. A capability marked `SYNTHETICALLY VERIFIED`
must not be described as pretrained or hardware verified.

Family adapter fixture parity checks local loading and canonical hook/logit
agreement; it does not enable native interventions. The MPS row records one
tiny synthetic GPT-2 fixture run on the current host, not a pretrained MPS
result. See [native runner and family adapter verification](../execution/native-family-adapter-verification.md)
for exact fixture digests, errors, and commands.

The completed scan is exploratory: 72 IOI-style prompts and 24 explicit-name
selection controls; 12 layer-0 heads; 2,304 forward passes; 0 missing cells.
For the IOI-style task, target identity and whether the target or alternative
is introduced first are counterbalanced within each template. The control is a
positive explicit-name task, not a matched neutral-context control. See
`research/001-name-prediction/limitations.md` before interpreting the effects.
