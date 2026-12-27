# Verification matrix

Statuses are evidence levels, not marketing claims.

| Capability | Implemented | Synthetic fixture test | Reference comparison | Pretrained checkpoint run | Hardware run | Evidence status |
| --- | --- | --- | --- | --- | --- | --- |
| Safetensors inspection and tensor mapping | Yes | Yes | N/A | Yes (GPT-2 checkpoint) | N/A | CHECKPOINT INSPECTED |
| Tensor statistics | Yes | Yes | N/A | Yes (GPT-2 checkpoint) | N/A | CHECKPOINT RUN |
| GPT-2 baseline next-token metrics | Yes | Yes | Yes (direct HF/PyTorch fixture) | Yes (CPU smoke run) | CPU only | REFERENCE PARITY |
| Browser GPT-2 baseline and residual-scale comparison | Yes | Yes | Yes (same pinned GPT-2 checkpoint vs Hugging Face, tested tokenization and logits) | Yes (built Workbench, local 4-token prompt) | Browser CPU; no GPU | BROWSER CPU REFERENCE PARITY; ONE-PROMPT ONLY |
| Native local JSON-lines runner | Yes | Yes | Yes (local runner fixture; no socket connection) | N/A | CPU protocol run | PROTOCOL TESTED |
| Native CUDA/MPS execution | No | Yes (rejection before model loading/probing) | No | No | No; disabled by policy | UNSUPPORTED BY POLICY |
| MLP-channel ablation | Yes | Yes | Yes (fixture semantics) | Yes (CPU smoke run) | CPU only | CHECKPOINT RUN |
| Attention-head ablation | Yes | Yes | Yes (independent HF/PyTorch parity for layer-0/head-0) | Yes (layer-0 real GPT-2 scan) | CPU only | CHECKPOINT RUN |
| Layer contribution ablation | Yes | Yes | Fixture operation coverage | No independent pretrained run in this matrix | CPU only | FIXTURE OPERATION TESTED |
| Activation scaling | Yes | Yes | Yes (no-op and fixture semantics) | No independent pretrained run in this matrix | CPU only | REFERENCE PARITY |
| Reversible weight masking | Yes | Yes | Yes (independent fixture checks) | Yes (CPU GPT-2 run) | CPU only | CHECKPOINT RUN |
| Bounded component scan | Yes | Yes | Contract/integration coverage | Yes (GPT-2 layer-0 scan, 192/192 cells, 96 examples) | CPU only | CHECKPOINT RUN |
| Bounded GPT-2 autonomous optimizer | Yes | Yes | Shared/SDK/MCP contracts and bridge/CLI route | Yes (pinned 80-row WinoGrande held-out objective and 18-row ARC regression; exact rerun matched) | CPU only | HELD-OUT CORRECT-ANSWER PROBABILITY IMPROVED; ACCURACY UNCHANGED |
| Separate GPT-2 sequence and choice evaluator | Yes | Yes (local generated GPT-2 fixtures) | Focused metric tests; no independent benchmark comparison | No independent pretrained benchmark evaluation | CPU only | SEQUENCE NLL/PERPLEXITY/EXACT MATCH AND CHOICE ACCURACY/ECE/BRIER; NOT OPTIMIZER-INTEGRATED |
| GPT-2 optimized-checkpoint export and independent reload | Yes | Yes | Runtime intervention parity and versioned history/contract validation | Yes (accepted pretrained stack exported, reloaded and independently evaluated in a separate CLI process) | CPU only | PRETRAINED EXPORT/RELOAD/EXECUTION; MAX LOGIT DIFFERENCE 0.0 |
| GPT-2 restore exact original checkpoint (native CLI) | Yes | Yes | Source/history descriptors and accepted fingerprint chain checked | Pinned public GPT-2 export restored to its exact source; restored directory then passed a one-example sequence evaluation | CPU file copy and inference | PRETRAINED RESTORE AND RE-EXECUTION; WORKBENCH/MCP UNAVAILABLE |
| GPT-2 undo one history entry and reevaluate | No | No | No | No | N/A | UNSUPPORTED |
| GPT-2 knowledge editing (ROME/MEMIT) | No | No | No | No | N/A | UNSUPPORTED |
| Browser GPT-2 autonomous optimizer and checkpoint export | No | No | No | No | No GPU path; native CPU optimizer only | UNSUPPORTED IN WORKBENCH |
| Activation capture | Yes | Yes | Hook/location tests | Yes (used by real CPU patch path) | CPU only | CHECKPOINT RUN |
| Activation patching | Yes | Yes | Explicit alignment/session tests | Yes (real GPT-2 CPU recovery run) | CPU only | CHECKPOINT RUN |
| GPT-2 family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | FIXTURE PARITY |
| Llama family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | FIXTURE PARITY |
| Llama native baseline and limited interventions | Yes | Yes | Deterministic one-layer Transformers fixture; intervention changes measured output and temporary hooks are removed | No | CPU | FIXTURE OPERATION TESTED; PRETRAINED PARITY UNVERIFIED |
| Mistral family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | FIXTURE PARITY |
| Qwen2 family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | FIXTURE PARITY |
| GPT-NeoX/Pythia family adapter canonical hooks | Yes | Yes | Yes (local Transformers fixture; exact logits/hooks) | No | CPU | FIXTURE PARITY |
| JSONL dataset experiments | Yes | Yes | No independent reference run; aggregate/failure/bootstrap and shared result-contract tests | Yes (two-row GPT-2 CPU smoke run) | CPU only | CHECKPOINT RUN |
| Artifact schema and consistency validation | Yes | Yes | Cross-language contract tests | N/A | N/A | CONTRACT TESTED |
| Browser Safetensors inspection | Yes | Yes | Browser tests | Not equivalent to native inference | WebGPU hardware not tested here | SYNTHETIC BROWSER TESTED |
| Browser Dense v1 bounded autonomous optimization and export | Partial | Yes | Paired sign-flip/bootstrap, export and reload tests | Dense fixtures only | Software adapter tests; physical GPU not probed | BROWSER DENSE V1 TESTED; TRANSFORMER OPTIMIZATION UNSUPPORTED |
| Browser transformer interventions | No | No | No | No | No | UNSUPPORTED |
| Mistral/Qwen2/GPT-NeoX experiment execution | No | No | No | No | No | UNSUPPORTED |
| MLX native execution | No | No | No | No | No | UNSUPPORTED |

The matrix deliberately distinguishes inspection compatibility from native
execution compatibility. Fixture parity does not imply pretrained or hardware
support. Llama has a limited CPU-only experiment path, but its fixture tests do
not establish pretrained checkpoint parity or quality improvement. Native
CUDA and MPS execution are rejected before model allocation; the probe reports
device-wide free GPU memory as unknown. For the family-adapter suite, source commit
`61950945224896f67896d820d9b76c5707de134a`, exact-head CI run `51127354079`,
and local native result 184/184 (including 24 family-fixture cases) are the
recorded evidence.

Family adapter fixture parity checks local loading and canonical hook/logit
agreement; it enables no operation by itself. See [native runner and family adapter verification](../execution/native-family-adapter-verification.md)
for exact fixture digests, errors, and commands.

The completed scan is exploratory: 72 IOI-style prompts and 24 explicit-name
selection controls; 12 layer-0 heads; 2,304 forward passes; 0 missing cells.
For the IOI-style task, target identity and whether the target or alternative
is introduced first are counterbalanced within each template. The control is a
positive explicit-name task, not a matched neutral-context control. See
`research/001-name-prediction/limitations.md` before interpreting the effects.
