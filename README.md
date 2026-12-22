# Alter

Reverse-engineer neural networks.

Alter is a local-first workbench for inspecting model weights and measuring how controlled interventions change a defined behavior. It includes a native Python engine and CLI, a browser workbench, an MCP service, versioned artifact contracts, and a small TypeScript SDK foundation.

## Current capabilities

- Inspect local Safetensors files and Hugging Face model directories; validate tensor metadata and calculate bounded tensor statistics.
- Run one-token target probability, positive-versus-negative logit difference, cross-entropy, or token-level perplexity experiments on local GPT-2-compatible checkpoints. Supported interventions include MLP-channel ablation, attention-head ablation, layer-contribution ablation, activation scaling, and reversible one-element weight masking.
- Capture explicit GPT-2 residual, attention, and MLP activations; patch reference activations into comparison prompts at explicit token positions; and export versioned patch results.
- Run bounded component scans and independent JSONL dataset experiments with retained failures, paired aggregates, and deterministic bootstrap summaries. Export and verify portable experiment artifacts.
- Inspect local Safetensors files in the browser under a combined 3,000,000,000-byte cap. The browser workbench executes the included deterministic fixture or selected local F32 weights that match the documented `alter-dense-safetensors-v1` config; other architectures remain inspection-only.
- Discover MCP tools and submit bounded local-engine jobs through the MCP bridge.
- Validate versioned experiment artifacts through `@alter/sdk`.

The native engine is exercised by deterministic GPT-2 tests and bounded CPU runs on an explicitly supplied local GPT-2 checkpoint. Its local weight-file SHA-256 is recorded; the revision string is operator-supplied and was not checked with the Hub. The CLI uses local files and never downloads weights automatically. CUDA inference, browser transformer interventions, GPT-NeoX/Pythia execution, and Llama execution remain unsupported or not exercised. See the [capability evidence matrix](docs/testing/verification-matrix.md) for evidence levels.

The current integrated verification run passed 149 JavaScript tests and 218 native Python tests, with the five-workspace build, lint, Ruff, formatting, and 12-case browser/axe matrix. The complete count and exact commands are maintained in [the canonical test-count record](docs/dev/test-counts.md). Research 001's balanced 96-example scan is complete; Head 10 is the largest-magnitude pooled task mean selected from 12 candidates, without multiple-comparison correction or held-out prompt evidence.

## Repository and deployment

- The GitHub repository is public: `https://github.com/Aule-Labs/alter`.
- The redesigned landing page and bundled-fixture workbench are deployed at [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/), personal-site commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`. Both Vercel deployments succeeded; live landing, workbench, documentation, `llms.txt`, and all seven assets returned HTTP 200. The deployed bundle is 323,443 bytes across 11 files.
- The workbench is at [rangan.xyz/alter-ai/workbench](https://rangan.xyz/alter-ai/workbench).
- Public browser documentation is indexed at [rangan.xyz/alter-ai/llms.txt](https://rangan.xyz/alter-ai/llms.txt), with the [Dense Safetensors format guide](https://rangan.xyz/alter-ai/dense-safetensors-v1.md).
- Static hosting serves client files only. Model files stay in the browser or on the machine running the native engine; Vercel does not run model inference.
- The npm workspaces are private and unpublished. Render deployment is prepared but intentionally deferred.

## Architecture

```text
Local model files ──> browser worker / supported WebGPU graph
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
- A WebGPU-capable browser for the browser experiment runner. Local Safetensors inspection does not require WebGPU.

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

Open the [workbench](https://rangan.xyz/alter-ai/workbench). Select local Safetensors files and an optional `config.json` to inspect tensor metadata and bounded statistics. The selected files are not uploaded. To execute selected weights, provide a config with `model_type: "alter-dense-safetensors-v1"`, 2–8 row-major F32 Dense layers, explicit input and target, and no more than 32 MiB of mapped weights and biases. WebGPU is required for execution; other Safetensors architectures remain inspection-only. See the [public documentation index](https://rangan.xyz/alter-ai/llms.txt) and [Dense format guide](https://rangan.xyz/alter-ai/dense-safetensors-v1.md).

See [workbench behavior](docs/browser/workbench.md) and [resource limits](docs/browser/resource-limits.md).

## MCP

The MCP server is an optional interface for supported operations. When configured, request inputs and results are sent to that MCP service. The bridge uses the local engine to access local model files; remote callers do not receive arbitrary filesystem or shell access. Setup and exact tool schemas are documented in [MCP setup](docs/mcp/setup.md) and [MCP tools](docs/mcp/tools.md).

## SDK

`@alter/sdk` is a minimal TypeScript foundation for typed contracts and artifact validation. It does not implement a transport client or published package. Its artifact validator is covered by the 12 passing shared-contract tests. See [SDK status](docs/sdk/overview.md).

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
