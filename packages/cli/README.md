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

The native engine inspects local Safetensors files and Hugging Face model directories, calculates tensor statistics, and executes bounded experiments on local GPT-2 compatible models when PyTorch, Transformers, and Safetensors are installed. It supports MLP channel ablation, attention head ablation, layer contribution ablation, activation scaling, reversible one-element weight masking, explicit activation capture/patching, JSONL dataset experiments, target-token probability, logit difference, cross-entropy, token-level perplexity, and bounded component importance scans. A weight mask changes one in-memory parameter temporarily; the original value is restored even if a forward pass fails, and model files are never rewritten. Activation patching requires explicit source/destination token positions and emits a separate versioned JSON result. Dataset experiments retain failed rows and label aggregate limitations. Logit difference uses each example's target token as the positive token and one negative token. Perplexity is `exp(mean next-token NLL)` over one-token evaluation targets, not full-sequence or corpus perplexity. Model-supplied code is not enabled. See the native verification record in ../../docs/architecture/engine.md#numerical-verification. CUDA inference has not been verified.
