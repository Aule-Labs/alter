# Alter

Alter is a local-first neural-network interpretability workbench. It inspects
model files, runs bounded experiments on explicitly supported local models,
compares a baseline with a named intervention, and exports measurements. File
size and tensor shape alone do not establish behavioral usefulness. Static
inspection is not model execution, and an observed intervention effect is
conditional evidence rather than a complete explanation of a model.

## Canonical entry points

- Public source repository: https://github.com/Aule-Labs/alter
- Landing page: https://rangan.xyz/alter-ai/
- Browser workbench: https://rangan.xyz/alter-ai/workbench
- This product guide: https://rangan.xyz/alter-ai/llms.txt
- Browser Dense format guide: https://rangan.xyz/alter-ai/dense-safetensors-v1.md
- Repository terms: https://github.com/Aule-Labs/alter/blob/main/LICENSE

The root LICENSE is the authority for repository terms. The landing page is a
static interface; it is not a hosted model inference service.

## Choose the path for your question

- **What tensors are in this local file?** Select local Safetensors files in
  the browser Workbench to inspect validated names, shapes, types, and bounded
  statistics. Statistics describe values; they do not explain what a tensor
  makes the model do.
- **Did an intervention change this GPT-2 result?** Use the native CLI with a
  local GPT-2-compatible checkpoint, local tokenizer, and Safetensors weights.
  Choose a prompt, one-token target, metric, and supported intervention, then
  compare the baseline with the modified result. The evidence applies to the
  selected inputs and operation.
- **Can I try an intervention in the browser?** The browser runs only the
  bundled deterministic Dense fixture or a matching
  `alter-dense-safetensors-v1` graph with WebGPU. It compares a baseline with a
  hidden-layer activation-scaling pass. This is a small Dense experiment, not a
  pretrained Transformer run.
- **Can Alter run a hosted API model?** No. Alter sends no inference prompts to
  hosted model APIs. Explicit remote metadata inspection can read configuration,
  index, and Safetensors headers, but it does not fetch tensor payloads or run
  the model.

For a file overview, choose model files in the browser Workbench. For a
behavior question on GPT-2, replace `<local-gpt2-path>` with a local checkpoint
directory and run:

```sh
node packages/cli/bin/alter.js experiment run <local-gpt2-path> \
  --prompt "The capital of France is" --target-token " Paris" \
  --intervention mlp-channel-ablation --layer 0 --channel 0 \
  --output result.alter.json
```

The CLI reference lists the supported metrics, interventions, and required
files. For a browser example, select **Try bundled dense fixture**; WebGPU must
be available. Keep the model, inputs, backend, budget, and evaluation the same
for the baseline and modified pass. An observed effect does not show that one
component uniquely implements a broad capability, that no alternate pathways
exist, or that an ablation fully removes a behavior.

## Landing page and product UI

The landing page at `/alter-ai/` explains the local-first workflow and its
support boundaries. Fig. 01 is a schematic matrix illustrating an intervention;
it is explicitly illustrative and is not measured model data. The product
screenshot shows browser tensor inspection of a local Dense test fixture. Its
sampled statistics are inspection output, and that screenshot fixture is not
presented as an inference result. Research 001 includes a measured SVG and a
summary of its experiment limits.

The workbench at `/alter-ai/workbench` lets a user choose local Safetensors
files, inspect tensor names and metadata, request bounded statistics, and, for
an exact supported Dense format, run a baseline and activation-scaling pass.
The empty state also offers a deterministic bundled dense fixture so the UI can
be evaluated without local model weights or a download. The fixture is synthetic
test data and does not represent a pretrained model.

## Browser workbench: support and data flow

The browser app reads files selected through the browser file picker. Model
files stay on the user's device; they are not uploaded to the static site host.
Static hosting serves application assets only. Optional MCP is a separate
configured service boundary that can receive bounded requests and results; it
does not receive the selected model files from the browser. The app does not
claim browser transformer inference. Valid Safetensors files outside the
executable subset can still be inspected when their headers pass validation.

Browser inspection reports validated tensor metadata and bounded sampled
statistics. Statistics are samples when the tensor is larger than the configured
sample budget. The viewer reports architecture metadata only when it appears in
the supplied files; a tensor collection without a supported graph is not a
runnable model. A Tier 0 metadata report can summarize validated configuration
fields, Safetensors headers, tensor counts, dtypes, and storage without executing
the weights. The model-derived memory report separates exact header-byte totals
from estimated cache, activation, hook, and overhead terms; missing dimensions
or dtypes stay unknown. A metadata report or estimate does not guarantee that
execution will fit.

Browser execution supports either the deterministic bundled fixture or a user
supplied `alter-dense-safetensors-v1` model. The supplied model must include a
matching `config.json`, an evaluation vector and target, and every declared
layer's mapped weight and bias tensors. Executable weights and biases must be
F32, row-major, correctly shaped, and referenced exactly once. The graph has
two to eight dense layers, dimensions no larger than 4,096, ReLU or no hidden
activation, and an unactivated final logits layer. Executable parameter tensors
are limited to 32 MiB. Other model architectures are inspection-only in the
browser.

The browser runs a baseline pass and a modified pass with a hidden-layer
activation-scaling intervention. It compares the selected output probability
and reports result details, backend, timing, and limitations. This verifies a
small mapped computation on the selected weights; it does not verify broad
language-model behavior or reveal a complete mechanism.

Browser resource safeguards include:

- Up to 3,000,000,000 selected model bytes combined.
- Up to 16 MiB for one Safetensors header and 32 MiB of headers combined.
- Up to 64 shards and 100,000 tensors combined.
- Up to 32 MiB of mapped Dense execution parameters.
- A 1 GiB estimated CPU memory guard and a 512 MiB budget for Alter-owned GPU
  buffers. These estimates do not include all browser or driver allocations.
- Up to 8 evaluation examples, 128 tokens of context, 8 scan candidates, and
  16 forward passes; one experiment at a time and a 120-second deadline.

These are admission and accounting limits, not a guarantee that a device can
run every file under the file-size cap. WebGPU availability and driver behavior
vary. If WebGPU is unavailable, the app reports the limitation. It does not
silently switch to an unverified inference path.

## Weight Diff and Conflict Radar

The Workbench compares selected Safetensors weights by exact tensor name. **Diff**
compares a base checkpoint with a target. **Conflict Radar** compares each of two
candidate changes against a common base and describes how those weight deltas
relate. Both read bounded tensor ranges on the CPU in a Web Worker. The Workbench
can read files explicitly selected from the local device or user-entered HTTP
Range sources; remote browser sources must allow CORS and honor exact byte-range
requests. The native `alter diff` and `alter radar` commands can also inspect
explicitly supplied local paths or HTTP/HTTPS sources. Alter never downloads a
complete checkpoint automatically.

For shape-compatible tensors, the reports include delta norms, relative change,
cosine similarity, maximum and mean absolute change, and the fraction of values
above the stated noise floor. Conflict Radar also reports candidate-delta
similarity, sign-conflict rate, active overlap, and delta-magnitude ratio. The
defaults are F32 `1e-6`, F16 `1e-3`, and BF16 `1e-2`; each tensor uses the
largest default among its compared dtypes unless a positive run-wide override
is given. Reports record thresholds, source header/config hashes, resource
accounting, warnings, and per-tensor outcomes. They do not contain raw tensor
values or checkpoint bytes.

The Workbench downloads versioned JSON reports and SVG visualizations. The
native CLI's `--html` option writes a self-contained HTML report; the Workbench
does not provide that HTML output action.

Missing tensors, incompatible shapes, unsupported dtypes, and non-finite values
are reported explicitly. Recognized vocabulary embeddings or output heads may
compare a common row prefix when only the first dimension differs. Other shape
mismatches receive no metrics. Canonical family-name mapping for GPT-2,
Llama/Mistral/Qwen, and GPT-NeoX/Pythia helps categorize tensor names only; it
does not establish model execution support. Radar labels such as `aligned` or
`high_conflict` describe weight geometry. They do not predict outputs, model
behavior, or merge quality.

The native reader has a 256 MiB ceiling for its accounted decoded numeric
working set, which callers may lower. It is not a total process-memory cap:
headers, descriptors, rollups, report rows, and retained selectors use
additional memory. `peakDecodedBytes` is an accounting estimate for live
numeric chunks, not measured process RSS. Optional native attention-head slices
are capped at 4,096 per tensor and 25,000 per run. Regex filters allow at most
256 expressions of at most 4,096 characters, with a 10 ms per-name search
timeout and the operation deadline. Browser comparisons do not emit head
slices; the UI can load a versioned native JSON report to view them. Native
head slices are emitted only when every compared source has a complete and
identical query-head, KV-head, and head-dimension tuple. An unavailable layout
adds `head_layout_unavailable`; differing layouts add `head_layout_mismatch`.
In either case, ordinary tensor metrics remain available and the unsafe slices
are omitted.

The bundled comparison fixture is synthetic and deterministic. It lets a user
try the report UI without supplying a checkpoint and does not represent a
pretrained model. Read the [Weight Diff and Conflict Radar guide](https://github.com/Aule-Labs/alter/blob/main/docs/models/weight-diff-radar.md),
[CLI reference](https://github.com/Aule-Labs/alter/blob/main/docs/cli/diff-radar.md),
and [interface contract](https://github.com/Aule-Labs/alter/blob/main/docs/dev/weight-diff-radar-interface.md)
for the full support boundaries.

## Model access and provider boundary

Alter has no adapter for a closed or API-only model and does not send inference
prompts to a hosted model provider. It does not download model weights
automatically. A user supplies files for local execution. Explicit remote
metadata inspection is separate: it can read a remote configuration, index, and
Safetensors headers, but does not fetch tensor payloads or execute the model.

The optional MCP service is a separate coordination boundary. Its local bridge
runs supported work on the machine that has model files; the service does not
perform cloud inference.

## Native engine and command-line interface

The optional Python engine and Node CLI run against model files already on the
user's computer. Alter does not download model weights automatically and does
not execute model-supplied code. The explicitly supported native experiment
path is local Hugging Face GPT-2-compatible causal language models with a usable
local tokenizer and Safetensors weights. The exercised pretrained path is CPU;
CUDA parity and performance have not been tested. No other family is enabled
for native experiments.

The CLI can inspect models and tensor metadata, compute deterministic sampled
tensor statistics, run bounded experiments, verify and compare artifacts, scan
a supplied candidate set, run JSONL dataset experiments, and perform explicit
activation patching. See the [CLI reference](https://github.com/Aule-Labs/alter/blob/main/docs/cli/commands.md)
for exact commands and arguments.

Supported native measurement objectives include target-token probability,
positive-minus-negative target-token logit difference, next-token
cross-entropy, and one-token perplexity. Perplexity is computed over the
supplied one-token targets; it is not corpus or full-sequence perplexity. Every
reported aggregate is limited to the supplied examples and completed rows.

The GPT-2 intervention surface includes MLP-channel ablation, attention-head
ablation, layer-contribution ablation, activation scaling, reversible in-memory
weight masking, and explicit activation capture and patching. A component scan
ranks supplied ablation candidates by the observed effect; it is not a full
automated circuit-discovery method. Weight masking does not write model files.

Versioned experiment artifacts record model identity and fingerprint,
evaluation, intervention, budget, measurements, warnings, and limitations.
Artifacts do not include model weights or local file paths by default. Artifact
validation checks recorded structure and consistency; it does not independently
reproduce an experiment.

The deterministic family-adapter suite in
[the verification record](https://github.com/Aule-Labs/alter/blob/main/docs/execution/native-family-adapter-verification.md)
compares small synthetic Safetensors fixtures with pinned Transformers reference
models. At source commit `61950945224896f67896d820d9b76c5707de134a`, exact-head
CI run `51127354079` passed; the local native suite passed 184/184, including
24 synthetic family-fixture tests. This establishes loader and canonical-hook
parity only for the tested configurations; it does not
establish pretrained checkpoint compatibility, tokenizer behavior, metrics,
interventions, or general support for Llama, Mistral, Qwen2, or
GPT-NeoX/Pythia. Those families remain unsupported for native experiments.

## Research 001: name preference

Research 001 is an exploratory GPT-2 layer-zero attention-head ablation study.
It uses 72 indirect-object-style task prompts and 24 explicit-name positive
control prompts. It measured 12 heads across 16 six-example evaluation groups:
12 task groups (three templates by four alternative names) and four control
groups. The 192 cells are 12 heads by 16 groups (144 task and 48 control).
The displayed metric is target-minus-alternative logit difference, with effect
defined as modified minus baseline. The landing figure shows all 12 heads and
per-template results. Head 10 has the largest-magnitude pooled task mean at
-1.621 logits across 72 prompts, selected from 12 candidate heads. The control
mean shown there is +0.595 logits over 24 prompts. The 192 comparisons have no
multiple-comparison correction.

These results depend on prompt templates and name groups. The explicit-name
condition is a positive control, not a matched neutral-context control. Only
group-level summaries are retained; prompt-level outcome values are not
available for a new analysis. The comparisons have no multiple-comparison
correction. They do not reproduce a complete IOI circuit, establish a unique
mechanism, or justify a general claim about model behavior. Read the linked
methodology, limitations, and reproduction record before interpreting the
figures.

## Optional MCP service and SDK

The MCP service is a separate interface and is not deployed as part of the
static landing site. When deliberately configured, a remote MCP client sends
requests to that service. A local bridge on a machine with model access runs
the native engine and returns bounded progress and results. API keys must stay
outside the repository and checked-in configuration. Sessions and jobs are
in-memory and do not survive a service restart. See the
[MCP setup guide](https://github.com/Aule-Labs/alter/blob/main/docs/mcp/setup.md)
and [MCP architecture](https://github.com/Aule-Labs/alter/blob/main/docs/architecture/mcp.md).

The TypeScript SDK provides versioned shared artifact and schema contracts; it
does not by itself supply inference or deploy a remote service. Static hosting,
native inference, and remote MCP operations remain separate.

## Privacy and scientific boundaries

- Local browser file selection does not send model weights to the landing host.
- The CLI and native engine operate on explicitly supplied local files; Alter
  does not download model weights automatically.
- There are no closed-model or API-only model adapters and no hosted inference
  calls. Optional remote MCP use sends bounded coordination requests and results
  to its configured service; the local bridge runs model work on the machine
  that has the files.
- Explicit remote metadata inspection reads configuration, index, and header
  data only; it does not fetch weight payloads or run inference.
- Inspection establishes file structure and reported statistics, not behavioral
  function.
- A measured change is conditional on model, inputs, metric, intervention,
  backend, budget, and implementation correctness.
- Ablation, parameter count, and file size do not establish speed improvement,
  permanent pruning, quantization, fine-tuning, or removal of a broad capability.
- GPT-NeoX/Pythia, Llama, Mistral, and Qwen2 native experiment execution,
  browser transformer interventions, CUDA parity, and physical-GPU WebGPU
  parity or performance are not supported claims.
- WebGPU device probes report fields exposed by the current browser and adapter.
  Fixed matmul and tiny prefill benchmark rates are measured for that session;
  they are not a general computer score or a forecast for a selected model.

## Source documentation

- [Browser workbench](https://github.com/Aule-Labs/alter/blob/main/docs/browser/workbench.md)
- [Browser resource limits](https://github.com/Aule-Labs/alter/blob/main/docs/browser/resource-limits.md)
- [Metadata reader](https://github.com/Aule-Labs/alter/blob/main/docs/models/metadata-reader.md)
- [Model memory estimate](https://github.com/Aule-Labs/alter/blob/main/docs/models/memory-estimator.md)
- [Family adapter interface](https://github.com/Aule-Labs/alter/blob/main/docs/models/family-adapter-interface.md)
- [Browser architecture](https://github.com/Aule-Labs/alter/blob/main/docs/architecture/browser.md)
- [Native engine](https://github.com/Aule-Labs/alter/blob/main/docs/architecture/engine.md)
- [CLI commands](https://github.com/Aule-Labs/alter/blob/main/docs/cli/commands.md)
- [Weight Diff and Conflict Radar](https://github.com/Aule-Labs/alter/blob/main/docs/models/weight-diff-radar.md)
- [Weight Diff and Conflict Radar CLI](https://github.com/Aule-Labs/alter/blob/main/docs/cli/diff-radar.md)
- [Research methodology](https://github.com/Aule-Labs/alter/blob/main/docs/research/methodology.md)
- [Research limitations](https://github.com/Aule-Labs/alter/blob/main/docs/research/limitations.md)
- [Verification matrix](https://github.com/Aule-Labs/alter/blob/main/docs/testing/verification-matrix.md)
- [Repository README](https://github.com/Aule-Labs/alter/blob/main/README.md)

## Maintenance and generated output

This file is the maintained source for the public LLM-readable product guide.
The web workspace runs `scripts/generate-llms.mjs` before `npm run dev` and
`npm run build`, which copies this content to `public/llms.txt`. Update this
source when supported behavior, UI, resource limits, research claims, or links
change; the generator automates publishing the source, not semantic discovery
of product changes from code.
