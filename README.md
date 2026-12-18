# Alter

Reverse-engineer neural networks.

Alter is a local-first workbench for inspecting model weights and measuring how controlled interventions change a defined behavior. It includes a native Python engine and CLI, a browser workbench, an MCP service, versioned artifact contracts, and a small TypeScript SDK foundation.

## Current capabilities

- Inspect local Safetensors files and Hugging Face model directories; validate tensor metadata and calculate bounded tensor statistics.
- Run one-token target probability, positive-versus-negative logit difference, cross-entropy, or token-level perplexity experiments on local GPT-2-compatible checkpoints. Supported interventions include MLP-channel ablation, attention-head ablation, layer-contribution ablation, activation scaling, and reversible one-element weight masking.
- Run bounded component scans and export and verify portable experiment artifacts.
- Inspect local Safetensors files in the browser under a combined 3,000,000,000-byte cap. The browser workbench executes the included deterministic fixture or selected local F32 weights that match the documented `alter-dense-safetensors-v1` config; other architectures remain inspection-only.
- Discover MCP tools and submit bounded local-engine jobs through the MCP bridge.
- Validate versioned experiment artifacts through `@alter/sdk`.

The native engine is exercised by synthetic GPT-2 tests and bounded CPU runs on a public, commit-pinned OpenAI GPT-2 checkpoint. A real pretrained weight-masking/logit-difference experiment passed through the MCP SDK, local bridge, Python engine, and artifact verifier. The CLI uses local files and does not download weights automatically. CUDA inference has not been verified; see [execution status](docs/execution/STATUS.md) for remaining release checks.

The final local matrix passed `npm test` 70/70 (contracts 12, CLI 4, browser/WebGPU 35, MCP 19), native pytest 54/54, build, and lint; audit reported zero vulnerabilities. The six shared-contract edge cases and both browser races have test coverage. Private source commit `1df9843808284d2f58c963b0f915ce813f5982a8` is pushed. GitHub CI run `50222350473` passed both JavaScript and native jobs, including Ruff and all 54 native tests. An earlier run exposed a Linux test-isolation issue; the fix is included in this commit.

## Repository and deployment

- The GitHub repository is **private**: `https://github.com/Aule-Labs/alter`.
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

## Requirements

- Node.js 20 or later and npm.
- Python 3.11 or later for the native engine. Use the same interpreter for dependency installation and CLI execution.
- PyTorch, Transformers 4.x, and Safetensors for native model execution. The CLI does not install these large dependencies automatically.
- A WebGPU-capable browser for the browser experiment runner. Local Safetensors inspection does not require WebGPU.

## Install from a private source checkout

Clone the repository using an account with access, then from the repository root:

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

Alter is licensed under the MIT License. The repository is currently private, so contributions require repository access. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
