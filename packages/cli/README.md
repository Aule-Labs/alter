# Alter CLI

The `alter` executable is a lightweight Node.js front end to the local Python engine. The npm workspace is private and is not published. It does not bundle or install PyTorch.

From the repository root, install the engine in the Python environment used by the CLI:

```sh
# Windows: use the same launcher as the CLI.
py -3 -m pip install -e "packages/engine[native]"
# macOS/Linux:
python3 -m pip install -e "packages/engine[native]"
npm ci
node packages/cli/bin/alter.js --help
```

Set `ALTER_PYTHON` to choose a specific Python executable. `--help`, `--version`, and subcommand help work without the engine installed. `alter doctor` reports whether native dependencies are ready. The Python engine can also be installed without its large native dependencies for Safetensors inspection:

```sh
# Windows:
py -3 -m pip install -e packages/engine
# macOS/Linux:
python3 -m pip install -e packages/engine
```

`alter inspect <path> --json` is the metadata-only Tier 0 path. It reads local
config, an optional Safetensors index, and tensor headers through the bounded
metadata reader; tensor payloads are not loaded and no model is downloaded.
`alter model inspect` remains the native execution-manifest command.

The native engine inspects local Safetensors files and Hugging Face model directories, calculates tensor statistics, and executes bounded experiments when PyTorch, Transformers, and Safetensors are installed. GPT-2-compatible models support MLP channel ablation, attention head ablation, layer contribution ablation, activation scaling, reversible one-element weight masking, explicit activation capture and patching, JSONL dataset experiments, target-token probability, logit difference, cross-entropy, token-level perplexity, bounded component importance scans, and a bounded development-search/held-out-gate optimizer.

Llama has a separate, limited CPU-only experiment path for MLP channel ablation, attention/MLP output scaling or ablation, and reversible one-element weight masking. It is tested with a tiny locally generated Transformers model; pretrained checkpoint parity and quality improvement are unverified. Llama activation capture, patching, head ablation, and component scans are rejected. Other families remain inspection-only unless the per-architecture capability report says otherwise. All native inference, interventions, activation operations, and benchmarks are CPU-only; CUDA, MPS, and MLX execution are disabled. Native tools do not query GPU runtimes, so device-wide free GPU memory is unknown. The browser workbench's supported WebGPU path remains separate and limits Alter-owned GPU allocations to 512 MiB; it does not report device-wide free memory. A weight mask changes one in-memory parameter temporarily; the original value is restored even if a forward pass fails, and model files are never rewritten. Activation patching requires explicit source/destination token positions and emits a separate versioned JSON result. Dataset experiments retain failed rows and label aggregate limitations. Logit difference uses each example's target token as the positive token and one negative token. Perplexity is `exp(mean next-token NLL)` over one-token evaluation targets, not full-sequence or corpus perplexity. Model-supplied code is not enabled. See the native verification record in ../../docs/architecture/engine.md#numerical-verification.
Llama has a separate, limited CPU-only experiment path for MLP channel ablation, attention/MLP output scaling or ablation, and reversible one-element weight masking. It is tested with a tiny locally generated Transformers model; pretrained checkpoint parity and quality improvement are unverified. Llama activation capture, patching, head ablation, and component scans are rejected. Other families remain inspection-only unless the per-architecture capability report says otherwise. All native inference, interventions, activation operations, and benchmarks are CPU-only; CUDA, MPS, and MLX execution are disabled. Native tools do not query GPU runtimes, so device-wide free GPU memory is unknown. The browser workbench's supported WebGPU path remains separate and limits Alter-owned GPU allocations to 512 MiB; it does not report device-wide free memory. A weight mask changes one in-memory parameter temporarily; the original value is restored even if a forward pass fails, and model files are never rewritten. Activation patching requires explicit source/destination token positions and emits a separate versioned JSON result. Dataset experiments retain failed rows and label aggregate limitations. Logit difference uses each example's target token as the positive token and one negative token. Perplexity is `exp(mean next-token NLL)` over one-token evaluation targets, not full-sequence or corpus perplexity. Model-supplied code is not enabled. See the native verification record in ../../docs/architecture/engine.md#numerical-verification.

`alter experiment optimize <model-path> --request <json-file> --json` runs the bounded native optimizer. Its JSON request requires separately wrapped development and held-out EvaluationSpecs with `{datasetId, revision, split, source, examplesSha256}` provenance; the hash covers RFC 8785/JCS canonical UTF-8 bytes for the full EvaluationSpec. Candidate selection uses development data and named development regression sets. The final cumulative stack is checked once against independent held-out objective and regression sets, then rejected as a whole if the threshold, regression limits, paired sign-flip test, or one-sided bootstrap lower bound fails. Successful output is a runtime intervention configuration. Add `--export-checkpoint <new-directory>` to export an accepted result as a separate executable GPT-2 Safetensors checkpoint with tokenizer files. Export only accepts globally applied intervention kinds with exact tensor mappings, refuses an existing destination, reloads the staged output, and checks logits against the runtime hooks before publishing. The source checkpoint is not rewritten. Dataset source and split independence are caller-attested; disjoint row keys and hashes do not prove independent provenance. Statistical assumptions and the limited GPT-2 support boundary are included in the result.

The separate `alter experiment export-checkpoint <model-path> --request <request.json> --result <result.json> --destination <new-directory> --export-id <id> --json` command exports a previously accepted result. It binds SHA-256 hashes of the exact request and result file bytes and writes a versioned result plus a sibling `<new-directory-name>.alter-history.v1.json` sidecar. The sidecar chains the original checkpoint fingerprint through each serialized intervention prefix and records the cumulative held-out gate and a replay-from-source reversal strategy. Both paths must be new; the original checkpoint remains unchanged. The history records a replay recipe, but the CLI does not yet expose removing one intervention and re-evaluating the resulting stack.

`alter model evaluate <model-path> --input <evaluation.json> [--output <result.json>] --json` runs standalone GPT-2 sequence or multiple-choice evaluation on a local checkpoint. Sequence examples report token-level NLL, token perplexity, and greedy exact-match accuracy; multiple-choice examples report accuracy, 10-bin expected calibration error, and multiclass Brier score over explicit answer options. Evaluation is CPU-only, local-files-only, and bounded by model size, estimated memory, context, example count, target length, forward passes, and timeout. This scoring command does not feed the autonomous optimizer or change its versioned result contract.
