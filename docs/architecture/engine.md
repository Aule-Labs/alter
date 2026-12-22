# Native engine

`packages/engine` is a Python package that inspects local Safetensors models and runs bounded experiments through PyTorch and Hugging Face Transformers. `packages/cli` is a Node executable that forwards supported commands to the local Python module. Neither package uploads model files.

Tier 0 metadata inspection is also available for an explicitly supplied
remote HTTP or HTTPS model URL. It fetches bounded config/index JSON and uses
HTTP Range requests for Safetensors prefixes and headers only; it never
downloads tensor payloads. Native execution continues to require local files.
For local files, `alter inspect <path>` exposes the same metadata-only reader
at the CLI; `alter model inspect <path>` remains the execution-manifest path.

## Supported checkpoint path

The native execution path accepts local Hugging Face GPT-2-compatible causal language model directories with a usable local tokenizer and Safetensors weights. The loader uses local files only and does not enable model-supplied code. Unknown architectures, unsupported layouts, missing tokenizers, and ambiguous target-token mappings fail explicitly.

`alter-engine-runner` provides the local JSON-lines native interface on stdin/stdout. Its versioned protocol accepts local model paths and returns package versions, requested/actual device, loaded parameter dtype, per-file SHA-256 digests, and the manifest fingerprint. It opens no network listener and Transformers loading stays `local_files_only=True` with `trust_remote_code=False`.

`alter_engine.family_adapters` maps GPT-2, Llama, Mistral, Qwen2, and GPT-NeoX/Pythia module names to the canonical hook vocabulary and can compare a local load with a Transformers reference. The Llama, Mistral, Qwen2, and GPT-NeoX/Pythia entries currently pass deterministic tiny-fixture hook/logit parity only. They are not enabled for native experiment metrics or interventions, and no pretrained-checkpoint results are available for them. The GPT-2 experiment boundary above remains the only one enabled for interventions.

Mixtral and Qwen2 MoE remain inspection-only; their routing and mixture-of-experts module layouts do not yet have an adapter fixture.

Safetensors inspection is broader than model execution: the parser validates headers, tensor shapes, dtypes, byte ranges, shard indexes, duplicate keys, and path boundaries before it reads requested tensor values. Before JSON parsing, it preflights every shard's 8-byte header prefix and enforces a 16 MiB per-header limit, a 32 MiB combined header limit, at most 128 shards, and at most 50,000 tensors. Model manifests report only architecture fields present in metadata. Tensor statistics are sampled deterministically when the requested tensor exceeds the sample budget.

Tier 0 metadata inspection and the new stdio runner load shared runtime limits
v1 for the 16 MiB per-header, 32 MiB aggregate-header, 1 MiB config/index
JSON, and 120,000 ms operation bounds. The runner's serialized JSONL request
cap is 256 KiB. Its deadline includes local preflight and file identity
hashing, then passes only the remaining time into experiment execution. The
synchronous reader and model loader cannot be interrupted mid-system-call, so
they report timeout after the current call returns. The older standalone
native CLI experiment budget remains 30 minutes. Browser worker messages use
structured-clone Blob and typed-array data and have no serialized JSON request
byte cap. Browser and native metadata shard/tensor limits remain separate at
64/100,000 and 128/50,000 respectively.

Family adapter loading reads config and Safetensors headers before model
construction. It estimates resident bytes from validated architecture
dimensions and tensor metadata, reserves room for two float32-equivalent
parameter copies, and checks available host memory and the selected CUDA or
MPS memory report before `from_pretrained`. The estimate is a conservative
admission check, not a measured peak-memory guarantee. Hook verification checks
projected float32 capture bytes before copying hook values to CPU and keeps a
second check after conversion.

## Experiment flow

1. Validate the request and local model against the selected budgets.
2. Load the model and tokenizer with remote code disabled.
3. Tokenize each input and resolve exactly one target token.
4. Run the baseline forward pass and measure target-token probability.
5. Install a temporary intervention hook on the selected GPT-2 component.
6. Run the same evaluation examples and collect modified measurements.
7. Remove hooks, compare metrics, and optionally summarize selected activations.
8. Emit a versioned experiment artifact with the model identity, evaluation, interventions, resource budget, measurements, warnings, and limitations.

The native runner supports target-token probability, positive-minus-negative target-token logit difference, next-token cross-entropy, and token-level perplexity. Logit difference requires exactly one negative token per evaluation; cross-entropy is next-token negative log-likelihood, and perplexity is `exp(mean cross-entropy)` over the supplied one-token targets, not corpus or full-sequence perplexity. Every metric describes only the supplied examples.

## Interventions and scans

The engine implements:

- MLP-channel ablation: zero one intermediate MLP channel.
- Attention-head ablation: zero the selected head's value projection in GPT-2's supported fused QKV layout.
- Layer contribution ablation: remove the selected attention or MLP module output.
- Activation scaling: multiply the selected attention or MLP module output by a bounded factor.
- Weight masking: temporarily replace one flattened value in a supported named GPT-2 weight tensor for the modified pass, then restore it in memory. This does not write model files.

An importance scan evaluates a bounded candidate list one candidate at a time, measures the difference on the supplied examples, and ranks candidates by absolute effect. It is an ablation ranking, not ACDC or another full automated circuit-discovery method.

Activation patching is exposed as `experiment patch`. It captures one explicit
location from a reference prompt and replaces selected destination positions in
a comparison prompt. Supported GPT-2 locations are `resid_pre`, `resid_post`,
`attn_out`, `mlp_out`, and `mlp_intermediate`. Source and destination position
lists must have equal lengths; there is no implicit alignment. The command
emits a separate versioned patch result with reference, comparison, patched,
and normalized-recovery measurements.

`experiment dataset` reads local JSONL rows with `id`, `prompt`, `target`, and
optional `alternative`/`metadata` fields. It runs rows independently, retains
failures, and reports completed/failed counts, mean/median paired effects,
dispersion, and an optional deterministic bootstrap interval. Aggregate values
use completed rows only and are explicitly labeled exploratory.

## Resource boundaries

Defaults from `DEFAULT_BUDGET` apply to the standalone native engine/CLI:

| Limit | Default |
| --- | ---: |
| Model files | 10 GiB combined |
| Estimated CPU model memory | 32 GiB |
| CUDA model memory | 0 bytes (CUDA execution requires an explicit positive budget) |
| Context | 1,024 tokens |
| Batch size | 1 |
| Evaluation examples | 128 |
| Forward passes | 256 |
| Candidate components | 32 |
| Operation duration | 30 minutes |
| Concurrent experiments per native request | 1 |

The JSON-lines runner clamps its operation to the shared 120-second maximum,
including identity hashing and metadata preflight. It can honor a shorter
request budget. It does not change the separate 30-minute CLI default.

The CPU estimate is three times the total model-file size; CUDA checks reported free memory and MPS checks PyTorch's recommended process memory minus current MPS allocation. `maxGpuBytes` must be positive for either accelerator. These estimates are admission controls, not measurements of the process's actual peak resident memory. The engine does not promise that all allocations are captured by the estimate. A tiny local GPT-2 fixture completed on MPS on the current development host; CUDA was not tested by this work.

MLX is unsupported by the current native runner. It uses PyTorch Transformers model classes, while MLX inference requires a separate model-loading and execution backend. A request for the `mlx` device fails with `BACKEND_UNAVAILABLE`.

The local runner and adapter evidence boundary are recorded in [ADR 0001](../decisions/0001-local-native-runner-and-family-parity.md).

Cancellation and timeout are checked after each forward pass, after each scan candidate, and before returning completed results. They cannot interrupt a Transformers model/tokenizer load already in progress or a PyTorch forward call already executing; the overrun is reported as soon as that call returns.

## Numerical verification

The initial numerical fixture is a locally initialized random-weight, one-layer GPT-2-compatible checkpoint (seed 17, vocabulary size 4, hidden size 8, two attention heads, MLP size 16), evaluated on CPU with a local WordLevel tokenizer. All four supported interventions produced a measured change; exact probabilities and deltas are in the [native handoff](../execution/handoffs/alter-cli.md#numerical-execution-evidence).

The initial synthetic run verifies loading and execution for the first four intervention types; it does not establish broad model behavior or CUDA compatibility. The later pretrained run below separately exercised weight masking with logit difference.

A separate smoke test used public Hugging Face checkpoint openai-community/gpt2, pinned to commit 607a30d783dfa663caf39e06633721c8d4cfcd7e. The Hugging Face model card identifies the checkpoint as pretrained under the MIT license. The model.safetensors SHA-256 matched the Hub API LFS hash before running (prefix 248dfc, suffix d3a707). Inspection identified GPT-2, 137,022,720 parameters, 160 tensors, and 550,959,737 model bytes. The model was kept under the operating-system temp directory and was not added to the repository.

With TRANSFORMERS_OFFLINE=1 and HF_HUB_OFFLINE=1, a CPU run used one example and two forwards: prompt “The capital of France is”, target token “ Paris”, and layer-0 MLP-channel-0 ablation. Baseline target probability was 0.03224492073059082; modified probability was 0.03393387421965599; delta was +0.0016889534890651703. Elapsed time was 3432.187 ms. Artifact e25d643f-7294-406b-8aa0-db65b421cde7.alter passed experiment verify.

This is one bounded compatibility smoke test on this checkpoint, not a quality or capability benchmark. It does not verify CUDA execution, browser execution, or all GPT-2 variants.

A second offline CPU run on the same pinned checkpoint used reversible weight masking on `transformer.h.0.mlp.c_fc.weight` (flat index 0, replacement value 0) and logit difference for `Paris` versus `London`. The baseline was 2.7228546142578125, the modified value was 2.7230606079101562, and the delta was +0.00020599365234375; artifact `e85133ed-242f-417d-81fb-af510ba7ff97.alter` passed verification. The model file SHA-256 was unchanged before and after. This single CLI run verifies that operation on this checkpoint; it is not a broad performance or model-quality benchmark.

## Current verification status

The runs above are operation-specific evidence, not a current-branch test total. The integrated build, test, lint, deployment, and remaining verification status is maintained in [execution status](../execution/STATUS.md). Refresh that record after the final integrated run; this page makes no separate claim about current integrated counts.

## Error handling and artifacts

The engine uses stable error codes for invalid requests, unsupported formats/architectures, resource-limit rejection, backend availability, timeout, and cancellation. The Node CLI maps these errors to nonzero exit statuses and prints structured errors when `--json` is set.

Artifacts are validated by the shared TypeScript contract and by the Python engine validator. The Python verifier checks schema version, ISO date-times, required resource-budget fields, finite bounded probabilities and metrics, metric consistency with measured examples, optional activation captures, and `<experiment ID>.alter` identity. Artifacts omit local filesystem paths and credentials. Capture summaries are optional and contain shape, dtype, mean, standard deviation, min, max, and L2 norm for baseline and modified activations. Current contract and integration test evidence is recorded in [execution status](../execution/STATUS.md).
