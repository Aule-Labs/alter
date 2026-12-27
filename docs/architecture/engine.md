# Native engine

`packages/engine` is a Python package that inspects local Safetensors models and runs bounded experiments through PyTorch and Hugging Face Transformers. `packages/cli` is a Node executable that forwards supported commands to the local Python module. Neither package uploads model files.

Tier 0 metadata inspection is also available for an explicitly supplied
remote HTTP or HTTPS model URL. It fetches bounded config/index JSON and uses
HTTP Range requests for Safetensors prefixes and headers only; it never
downloads tensor payloads. Native execution continues to require local files.
For local files, `alter inspect <path>` exposes the same metadata-only reader
at the CLI; `alter model inspect <path>` remains the execution-manifest path.

## Supported checkpoint path

The native execution path accepts local Hugging Face GPT-2-compatible causal language model directories with a usable local tokenizer and Safetensors weights. GPT-2 has the full tested intervention path described below. Llama has a separate, limited CPU-only path for MLP-channel ablation, attention/MLP output ablation or scaling, and reversible one-element weight masking. That path was exercised with a tiny locally initialized Transformers fixture only; pretrained Llama parity and quality improvement are unverified. Unknown architectures, unsupported layouts, missing tokenizers, and ambiguous target-token mappings fail explicitly.

`alter-engine-runner` provides the local JSON-lines native interface on stdin/stdout. Its versioned protocol accepts local model paths and returns package versions, requested/actual device, loaded parameter dtype, per-file SHA-256 digests, and the manifest fingerprint. It opens no network listener and Transformers loading stays `local_files_only=True` with `trust_remote_code=False`.

`alter_engine.family_adapters` maps GPT-2, Llama, Mistral, Qwen2, and GPT-NeoX/Pythia module names to the canonical hook vocabulary and can compare a local load with a Transformers reference. The Llama, Mistral, Qwen2, and GPT-NeoX/Pythia adapter parity records are deterministic tiny-fixture evidence. Only GPT-2 and the explicitly limited Llama path are enabled for native experiments. No pretrained Llama checkpoint result is available. Mistral, Qwen2, and GPT-NeoX/Pythia remain inspection and fixture-parity only.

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
parameter copies, and checks available host memory before `from_pretrained`.
Native model execution is CPU-only: CUDA and MPS are rejected before model
allocation, and the native device probe does not query accelerator capacity.
The estimate is a conservative admission check, not a measured peak-memory
guarantee. Hook verification checks projected float32 capture bytes before
copying hook values to CPU and keeps a second check after conversion.

## Experiment flow

1. Validate the request and local model against the selected budgets.
2. Load the model and tokenizer with remote code disabled.
3. Tokenize each input and resolve exactly one target token.
4. Run the baseline forward pass and measure target-token probability.
5. Install a temporary intervention hook on a component explicitly supported for the selected GPT-2 or Llama family.
6. Run the same evaluation examples and collect modified measurements.
7. Remove hooks, compare metrics, and optionally summarize selected activations.
8. Emit a versioned experiment artifact with the model identity, evaluation, interventions, resource budget, measurements, warnings, and limitations.

The native runner supports target-token probability, positive-minus-negative target-token logit difference, next-token cross-entropy, and token-level perplexity. Logit difference requires exactly one negative token per evaluation; cross-entropy is next-token negative log-likelihood, and perplexity is `exp(mean cross-entropy)` over the supplied one-token targets, not corpus or full-sequence perplexity. Every metric describes only the supplied examples.

## Interventions and scans

The engine implements:

- MLP-channel ablation: zero one intermediate MLP channel.
- Attention-head ablation: zero the selected head's value projection in GPT-2's supported fused QKV layout.
- Layer contribution ablation: remove the selected attention or MLP module output for GPT-2 or Llama.
- Activation scaling: multiply the selected attention or MLP module output by a bounded factor for GPT-2 or Llama.
- Weight masking: temporarily replace one flattened value in a supported named GPT-2 or Llama weight tensor for the modified pass, then restore it in memory. This does not write model files.
- Llama MLP-channel ablation: zero one intermediate channel in the Llama MLP up-projection output.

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

## Autonomous optimizer — bounded GPT-2 slice

`experiment optimize <model-path> --request <json-file> --json` runs the
current native optimizer. It generates a deterministic pool of at most eight
GPT-2 candidates from four intervention kinds: MLP-channel ablation,
attention-head ablation, layer-contribution ablation, and activation scaling.
The caller supplies one directly paired objective metric and sets of named
regression metrics. Target-token probability, logit difference, and
cross-entropy are supported; perplexity is rejected for optimization because
the current engine defines it as `exp(mean cross-entropy)`, not a mean of
paired per-example perplexities.

Candidate selection and iterative stacking use development data only. The
engine reloads the original checkpoint for each candidate, applies the
current proposal in memory, cleans temporary hooks/masks after each evaluation,
and checks development regression limits. It evaluates the final cumulative
proposal once on held-out objective and regression sets. It rejects the whole
proposal if the threshold, any regression limit, the paired sign-flip test, or
the one-sided paired bootstrap lower bound fails. The held-out split is never
used to rank or retry candidates. A one-pair held-out run is reported as
statistically unverified and cannot be accepted.

Every evaluation set carries dataset id, revision, split, source, and a
lowercase SHA-256 over the complete RFC 8785/JCS canonical `EvaluationSpec`.
The engine verifies this hash before loading model weights and rejects exact
semantic row overlap between development and held-out sets. Dataset source and
split independence remain caller-attested; a digest and row-disjointness do
not prove independent provenance. Result JSON contains numeric evidence and
dataset descriptors but never evaluation prompts.

Optimizer limits are stricter than the general experiment defaults: at most
eight candidates and eight iterations; 128–10,000 statistical resamples;
alpha from 0.0001 through 0.4999; and zero GPU bytes. Aggregate evaluation
examples and total forward passes must fit the request resource budget. Search
progress is written to stderr so stdout remains a single JSON result envelope.
The optimizer result contains an intervention configuration, not changed
checkpoint weights. GPT-2 manifests advertise this operation; other family
names do not gain it by inference.

`export_optimized_checkpoint` is a local Python API. It checks the source
checkpoint content hash, accepts only interventions it can represent exactly,
writes Safetensors and tokenizer files to a new directory, reloads the output,
and compares logits with the accepted intervention stack. The CLI exposes
`experiment optimize --export-checkpoint` and `experiment export-checkpoint`;
MCP exposes `alter_export_optimized_checkpoint` through its local bridge. The
SDK validates the versioned request, result, and history contracts; it does
not write checkpoint files. The browser Workbench does not export native GPT-2
checkpoints. One accepted pinned pretrained result was exported and
independently reloaded with a maximum logit difference of `0.0` at tolerance
`1e-5`. The source is preserved. The CLI can restore the exact original source
into a new directory after checking the exported checkpoint and history. It
does not remove an individual history entry or reevaluate a shortened stack;
those actions are not implemented in the Workbench or MCP either.

The GPT-2 optimizer is mechanically tested on deterministic, locally
initialized fixtures. Those tests cover candidate iterations, the one-time
held-out gate, rejection, fresh-load rollback, hook cleanup, and export parity.
One pinned public GPT-2 run also passed a narrow held-out correct-answer-marker
probability gate; exact same-sample replication matched its selected
interventions and export hashes. A separate answer-accuracy check found no
change. This objective is not task accuracy or a general capability measure.
See the [public evaluation bundle](../research/experiments/2026-12-26-gpt2-public-evaluation/README.md)
and [ADR 0006](../decisions/ADR-0006-bounded-gpt2-optimizer.md).

## Resource boundaries

Defaults from `DEFAULT_BUDGET` apply to the standalone native engine/CLI:

| Limit | Default |
| --- | ---: |
| Model files | 10 GiB combined |
| Estimated CPU model memory | 32 GiB |
| Native GPU memory | Not used; CUDA and MPS execution are rejected |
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

The CPU estimate is three times the total model-file size. It is an admission control, not a measurement of process peak memory, and the engine does not promise that every allocation is captured by the estimate. Native CPU-only execution does not use the browser WebGPU allocation budget. Browser execution has its own 512 MiB Alter-owned buffer cap and cannot report total device free memory; see [ADR 0004](../decisions/ADR-0004-cpu-native-bounded-webgpu.md).

MLX, CUDA, and MPS native execution are unsupported. The PyTorch Transformers runner is deliberately CPU-only; requests for GPU devices fail with `BACKEND_UNAVAILABLE` before model loading.

The local runner and adapter evidence boundary are recorded in [ADR 0001](../decisions/0001-local-native-runner-and-family-parity.md).

Cancellation and timeout are checked after each forward pass, after each scan candidate, and before returning completed results. They cannot interrupt a Transformers model/tokenizer load already in progress or a PyTorch forward call already executing; the overrun is reported as soon as that call returns.

## Numerical verification

The initial numerical fixture is a locally initialized random-weight, one-layer GPT-2-compatible checkpoint (seed 17, vocabulary size 4, hidden size 8, two attention heads, MLP size 16), evaluated on CPU with a local WordLevel tokenizer. All four supported interventions produced a measured change; exact probabilities and deltas are in the [native handoff](../execution/handoffs/alter-cli.md#numerical-execution-evidence).

The initial synthetic run verifies loading and execution for the first four intervention types; it does not establish broad model behavior or CUDA compatibility. The later pretrained run below separately exercised weight masking with logit difference.

A separate smoke test used public Hugging Face checkpoint openai-community/gpt2, pinned to commit 607a30d783dfa663caf39e06633721c8d4cfcd7e. The Hugging Face model card identifies the checkpoint as pretrained under the MIT license. The model.safetensors SHA-256 matched the Hub API LFS hash before running (prefix 248dfc, suffix d3a707). Inspection identified GPT-2, 137,022,720 parameters, 160 tensors, and 550,959,737 model bytes. The model was kept under the operating-system temp directory and was not added to the repository.

With TRANSFORMERS_OFFLINE=1 and HF_HUB_OFFLINE=1, a CPU run used one example and two forwards: prompt “The capital of France is”, target token “ Paris”, and layer-0 MLP-channel-0 ablation. Baseline target probability was 0.03224492073059082; modified probability was 0.03393387421965599; delta was +0.0016889534890651703. Elapsed time was 3432.187 ms. Artifact e25d643f-7294-406b-8aa0-db65b421cde7.alter passed experiment verify.

This is one bounded compatibility smoke test on this checkpoint, not a quality or capability benchmark. It does not verify CUDA execution, browser execution, or all GPT-2 variants.

A second offline CPU run on the same pinned checkpoint used reversible weight masking on `transformer.h.0.mlp.c_fc.weight` (flat index 0, replacement value 0) and logit difference for `Paris` versus `London`. The baseline was 2.7228546142578125, the modified value was 2.7230606079101562, and the delta was +0.00020599365234375; artifact `e85133ed-242f-417d-81fb-af510ba7ff97.alter` passed verification. The model file SHA-256 was unchanged before and after. This single CLI run verifies that operation on this checkpoint; it is not a broad performance or model-quality benchmark.

The limited Llama path was tested with a deterministic one-layer local
Transformers fixture. On one target-token probability example, the baseline
was `0.23645253479480743` and the modified result was `0.2364620715379715`
(delta `+9.5367431640625e-06`) after MLP output scaling to zero. The temporary
hook was removed after the run. This verifies the intervention code path on a
randomly initialized fixture only; it is not evidence of pretrained parity or
model-quality improvement.

## Current verification status

The runs above are operation-specific evidence, not a current-branch test total. The integrated build, test, lint, deployment, and remaining verification status is maintained in [execution status](../execution/STATUS.md). Refresh that record after the final integrated run; this page makes no separate claim about current integrated counts.

## Error handling and artifacts

The engine uses stable error codes for invalid requests, unsupported formats/architectures, resource-limit rejection, backend availability, timeout, and cancellation. The Node CLI maps these errors to nonzero exit statuses and prints structured errors when `--json` is set.

Artifacts are validated by the shared TypeScript contract and by the Python engine validator. The Python verifier checks schema version, ISO date-times, required resource-budget fields, finite bounded probabilities and metrics, metric consistency with measured examples, optional activation captures, and `<experiment ID>.alter` identity. Artifacts omit local filesystem paths and credentials. Capture summaries are optional and contain shape, dtype, mean, standard deviation, min, max, and L2 norm for baseline and modified activations. Current contract and integration test evidence is recorded in [execution status](../execution/STATUS.md).
