# Alter

Reverse-engineer neural networks.

Alter is a local-first workbench for inspecting model weights and measuring how controlled interventions change a defined behavior. It includes a native Python engine and CLI, a browser workbench, an MCP service, versioned artifact contracts, and a small TypeScript SDK foundation.

## Current capabilities

- Inspect local Safetensors files and Hugging Face model directories; validate tensor metadata and calculate bounded tensor statistics.
- Run a bounded native CPU GPT-2 autonomous optimizer through the engine, SDK, CLI, and MCP. It searches multiple interventions, evaluates a final proposal on held-out objective/regression sets, and rejects unsuccessful stacks.
- Export an accepted GPT-2 result to a separate Safetensors checkpoint with versioned history bound to the source and exact request/result bytes. The native CLI can restore the complete original checkpoint into a new directory. Removing one history entry and reevaluating the remaining stack is unsupported.
- Evaluate bounded GPT-2 sequence NLL/perplexity/exact match and multiple-choice accuracy/ECE/Brier on user-supplied local examples. This evaluator is not integrated into the optimizer.
- Run one-token target probability, positive-versus-negative logit difference, cross-entropy, or token-level perplexity experiments on local GPT-2-compatible checkpoints. Supported interventions include MLP-channel ablation, attention-head ablation, layer-contribution ablation, activation scaling, and reversible one-element weight masking.
- Capture explicit GPT-2 residual, attention, and MLP activations; patch reference activations into comparison prompts at explicit token positions; and export versioned patch results.
- Run bounded component scans and independent JSONL dataset experiments with retained failures, paired aggregates, and deterministic bootstrap summaries. Export and verify portable experiment artifacts.
- Inspect local Safetensors files in the browser under a combined 3,000,000,000-byte selection cap. The Workbench runs a supported GPT-2 F32 checkpoint on CPU for one prompt and one residual-scale comparison (128-token cap, estimated 1 GiB CPU allocation); it cannot run the native optimizer or export GPT-2 checkpoints. A separate Dense v1 path uses WebGPU with a 512 MiB Alter-owned allocation cap and supports bounded optimization/export.
- Discover MCP tools and submit bounded local-engine jobs through the MCP bridge, including GPT-2 optimization and accepted checkpoint export.
- Validate versioned experiment artifacts through `@alter/sdk`.

The native GPT-2 path is CPU-only; native CUDA and MPS execution are disabled. Llama has a narrow tiny-fixture CPU path only; pretrained Llama parity and quality improvement are unverified. TensorFlow/Keras, JAX/Flax, ONNX Runtime, MLX, and broader model-family support remain unsupported. The CLI uses local files and never downloads weights automatically. See the [capability evidence matrix](docs/testing/verification-matrix.md) for evidence levels.

One pinned GPT-2 optimization passed a held-out correct-answer-marker probability gate on 80 WinoGrande rows (+0.008708; one-sided p=0.000244; lower bound +0.005617) with an 18-row ARC regression set. Separate multiple-choice accuracy did not change (50/80 WinoGrande and 4/18 ARC correct before and after). The +0.001 gate was set after a pilot; this narrow probability result does not establish accuracy, reasoning, factuality, or calibration gains. The local experiment bundle is not yet a clean public reproduction release.

Current integrated verification in this isolated worktree passed 203 JavaScript tests (2 optional E2Es skipped), 340 native tests, five workspace builds, lint, Ruff, and 12 browser route/accessibility cases. The real public-checkpoint MCP optimize/export E2E passed 25 tests with one fixture E2E skipped; native restore and separate evaluation of both exported and restored GPT-2 checkpoints also passed. Research 001's 96-example attention scan remains exploratory and lacks multiple-comparison correction and held-out prompt evidence.

## Repository and deployment

- The GitHub repository is public: `https://github.com/Aule-Labs/alter`.
- The public site is [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/). The earlier deployed bundle is from personal-site commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`. The copy/layout update in this worktree is local only and has not been deployed.
- The workbench is at [rangan.xyz/alter-ai/workbench](https://rangan.xyz/alter-ai/workbench).
- Public browser documentation is indexed at [rangan.xyz/alter-ai/llms.txt](https://rangan.xyz/alter-ai/llms.txt), with the [Dense Safetensors format guide](https://rangan.xyz/alter-ai/dense-safetensors-v1.md).
- Static hosting serves client files only. Model files stay in the browser or on the machine running the native engine; Vercel does not run model inference.
- The npm workspaces are private and unpublished. Render deployment is prepared but intentionally deferred.

## Architecture

```text
Local model files ──> browser worker / supported WebGPU graph
        │
        ├───────────> browser GPT-2 CPU comparison
        │
        └───────────> Python engine <── Node CLI
                           ▲
                           │ bounded local bridge
                       MCP service

Shared TypeScript contracts and JSON Schemas define manifests, experiments, results, artifacts, budgets, jobs, and sessions.
```

See [architecture](docs/architecture/overview.md), the [engine](docs/architecture/engine.md), [browser](docs/architecture/browser.md), [MCP](docs/architecture/mcp.md), and [contracts](docs/architecture/contracts.md).

Start with the [documentation map](docs/README.md) or the [five-minute quickstart](docs/quickstart.md).

## Requirements

- Node.js 20 or later and npm.
- Python 3.11 or later for the native engine. Use the same interpreter for dependency installation and CLI execution.
- PyTorch, Transformers 4.x, and Safetensors for native model execution. The CLI does not install these large dependencies automatically.
- A WebGPU-capable browser for Dense v1 execution/optimization. GPT-2 browser comparison is CPU-only; local Safetensors inspection does not require WebGPU.

## Install from the source repository

Clone the repository, then from the repository root:

```sh
npm ci
```

Install the native backend in the same Python environment the CLI will use:

```powershell
# Windows
py -3 -m pip install -e "packages/engine[native]"
```

```sh
# macOS/Linux
python3 -m pip install -e "packages/engine[native]"
```

Run the CLI from the checkout:

```sh
node packages/cli/bin/alter.js --help
node packages/cli/bin/alter.js doctor --json
```

For a different Python executable, set `ALTER_PYTHON` to its path. Full instructions are in [CLI installation](docs/cli/installation.md).

## CLI examples

```sh
node packages/cli/bin/alter.js model inspect ./local-gpt2 --json
node packages/cli/bin/alter.js model tensors ./local-gpt2 --layer 0 --limit 50
node packages/cli/bin/alter.js model stats ./local-gpt2 --tensor transformer.h.0.mlp.c_fc.weight --json
node packages/cli/bin/alter.js experiment run ./local-gpt2 --prompt "hello" --target-token "world" --intervention mlp-channel-ablation --layer 0 --channel 0 --output run.alter.json
node packages/cli/bin/alter.js experiment patch ./local-gpt2 --reference-prompt "The capital of France is" --comparison-prompt "The capital of Germany is" --target-token " Paris" --layer 0 --location resid_pre --source-positions 3 --destination-positions 3 --output patch.json
node packages/cli/bin/alter.js experiment dataset ./local-gpt2 --dataset examples.jsonl --intervention attention-head-ablation --layer 0 --head 0 --output dataset-result.json
node packages/cli/bin/alter.js experiment verify run.alter.json
```

See [CLI commands](docs/cli/commands.md) for scan, comparison, JSON, cancellation, and resource flags.

## Browser workbench

Open the [workbench](https://rangan.xyz/alter-ai/workbench). Select local Safetensors files and an optional `config.json` to inspect tensor metadata and bounded statistics. Selected files stay in the browser. Compatible local GPT-2 F32 checkpoints can run a one-prompt CPU comparison against one residual-scale change. The full native GPT-2 optimizer/export flow is not available in the Workbench. Dense v1 is a separate WebGPU path for two to eight row-major F32 Dense layers, explicit input/target, and at most 32 MiB of mapped parameters. See the [public documentation index](https://rangan.xyz/alter-ai/llms.txt) and [Dense format guide](https://rangan.xyz/alter-ai/dense-safetensors-v1.md).

See [workbench behavior](docs/browser/workbench.md) and [resource limits](docs/browser/resource-limits.md).

## MCP

The MCP server is an optional interface for supported operations. When configured, request inputs and results are sent to that MCP service. The bridge uses the local engine to access local model files; remote callers do not receive arbitrary filesystem or shell access. Setup and exact tool schemas are documented in [MCP setup](docs/mcp/setup.md) and [MCP tools](docs/mcp/tools.md).

## SDK

`@alter/sdk` is a minimal TypeScript foundation for typed request/result contracts and artifact validation. It does not implement a transport client or published package. See [SDK status](docs/sdk/overview.md).

## Privacy and scientific limits

Browser model files remain in the browser. Native model paths and weights remain on the machine running Alter. MCP is a separate opt-in remote boundary. Never include tokens or local paths in exported artifacts.

An ablation measures an effect under a particular model, input set, metric, and intervention. It does not by itself establish a complete mechanism or show that a broad capability belongs to one component. Masking weights does not imply reduced latency or memory. See [research limitations](docs/research/limitations.md).

## Development and verification

```sh
npm ci
npm run build
npm test
```

```sh
# Windows
py -3 -m pip install -e "packages/engine[test]"
py -3 -m pytest tests/native -q
```

The full verification record is in [docs/testing/verification.md](docs/testing/verification.md). CI runs JavaScript builds/tests, package packing checks, and Python engine tests.

## License and contribution

Alter is licensed under the MIT License. Contributions and security reports are welcome through the public repository. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
