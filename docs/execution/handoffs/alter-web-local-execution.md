# Browser local execution follow-up

Date: 2026-12-18 01:54 UTC
Agent: alter-web
Workspace: C:\Users\Rangan Balaji\Desktop\Code\Alter AI

## Implemented

- Added alter-dense-safetensors-v1, a bounded local execution format that takes selected Safetensors files and an explicit config.json. The config maps every F32 row-major weight and bias tensor, layer dimensions and activation, evaluation input, and target index.
- The worker validates exact tensor names, shapes, dtype, finite values, ranges, and one-time mapping. It fingerprints normalized config plus mapped weight bytes.
- Executable weight and bias bytes are capped at 32 MiB before tensor reads/allocations. Config is capped at 1 MiB. Combined selected file bytes, including config, are capped at 3,000,000,000.
- Header parsing first reads only each 8-byte prefix. It enforces a 16 MiB per-file header cap and a 32 MiB aggregate header cap before reading any header JSON. Shard count is capped at 64; tensor entries are capped at 100,000 combined.
- Worker execution uses the selected local weights, WebGPU Dense path, and one activation-scale intervention. Cancellation is passed across file reads and async GPU mapping; operation timeout is 120 seconds. Alter-owned GPU buffers are tracked up to 512 MiB and released at completion/cancellation.
- JSON artifact metadata records configuration, evaluation, intervention, outputs, and executionFingerprintSha256 without embedding local weights. Artifact import needs the original local model/config to reproduce the run.
- Download helper removes the temporary anchor after clicking and defers object URL revocation for 60 seconds. Click failure revokes immediately.
- Public landing copy labels the repository private for collaborators; public docs use /alter-ai/llms.txt and /alter-ai/dense-safetensors-v1.md.

## Supported format

- model_type is alter-dense-safetensors-v1.
- 2–8 dense layers, each dimension 1–4,096. Weight tensors are F32 row-major [output_size, input_size]; biases are F32 [output_size]. Every Safetensors tensor must be mapped exactly once with the configured name and shape.
- Hidden activation is relu or none; final layer activation is none. Config includes evaluation.input and evaluation.target_index.
- A single activation-scale intervention targets layer 0 in the current UI, with scale from -1 to 2.
- WebGPU is required for selected-weight execution. Other Safetensors architectures, F16/quantized, attention, convolution, sparse, and model-supplied executable formats remain inspection-only.

## Verification

Commands completed successfully:
- npm run build -w @alter/shared
- npm run build -w @alter/sdk
- npm run build -w @alter/webgpu
- npm test -w @alter/webgpu
- npm run build -w @alter/web
- npm run lint

The browser suite passed 21/21 tests across 4 files with Vitest 5.1.2. It includes numerical worker-delegate comparisons against a CPU reference, the 32 MiB pre-read executable cap, 3 GB combined selection cap, 16 MiB per-file and 32 MiB aggregate header preflight using only 8-byte reads, 64-shard rejection before reads, 100,000 tensor-entry bound, cancellation across Blob and GPU mapAsync, and a download-helper test for click/removal/deferred URL revocation.

Root npm test ran the contract suite 5/5, CLI suite 4/4, and browser suite 21/21, then failed while compiling MCP: TS2304 Cannot find name ExperimentArtifact at services/mcp/src/bridge.ts:350:21. This file is outside the browser/webgpu scope.

The 318,653-byte output was measured before the duplicate-key browser parser fix. The latest rebuild after that fix is 320,782 bytes across 11 files (per the orchestrator). Earlier 316,905-byte and 318,653-byte measurements are superseded.

| Artifact | Raw | Gzip |
| --- | ---: | ---: |
| index.html | 0.69 kB | 0.39 kB |
| analysis.worker-C77mO32i.js | 37.19 kB | not emitted |
| index-Bd6uN7Lf.css | 18.85 kB | 4.84 kB |
| contracts-l0sNRNKZ.js | 0.00 kB | 0.02 kB |
| browser-engine-DGnKbQ6Z.js | 0.45 kB | 0.29 kB |
| index-Dnn46rxV.js | 8.59 kB | 3.00 kB |
| Workbench-nMSZdNPk.js | 23.18 kB | 7.41 kB |
| react-Bg9W9dCp.js | 223.18 kB | 69.22 kB |

Local preview on port 4173 returned HTTP 200 for:
- /alter-ai/
- /alter-ai/workbench
- /alter-ai/workbench/
- /alter-ai/llms.txt
- /alter-ai/dense-safetensors-v1.md

The browser previously displayed the landing page and direct workbench, including WebGPU availability and the fixture. The selected-file upload/run and artifact download were not verified in the browser because Computer Use was stopped by the user with Escape. No further Computer Use calls were made. The download helper is covered by a unit test, but that is not evidence of a real browser download.

Numerical test data used a synthetic 385-byte Safetensors file and 557-byte config in the system Temp folder; it was not pretrained. Fake WebGPU device tests exercise the shader path against a CPU reference. The fixture calculation produced target probability 0.450785 baseline and 0.425557 after setting hidden layer 0 scale to zero, difference -0.025227. This is test evidence, not a claim of selected-model execution on physical browser GPU.

## Deployment status

This work produced apps/web/dist locally and was not deployed. The production target is the /alter-ai/ route in TaxCollector23/ranganbalaji on main. After the MCP build issue is fixed, integrate this current dist, deploy, and verify live landing/workbench refresh, assets, docs, and selected-file/artifact export behavior.

## Landing redesign follow-up (2026-12-18 03:14 UTC)

Redesigned the landing page in a cool blue/white system with the reference's compact hierarchy: navigation, two-column hero, a weight-matrix schematic labeled “Dense weight matrix · schematic,” three unboxed capabilities, three concise numbered steps, a one-line privacy boundary, and footer. Removed the duplicate final CTA and separate matrix caveat; the SVG title and description mark it illustrative. The hero contains the planned `npm install -g @aule-labs/alter` command, an accessible copy button, and a “Not published yet” status; a separate `role=status` live region announces copy success/failure. CLI and MCP links identify collaborator-only access, footer Documentation points directly to the Dense guide, the MCP link is labeled Claude MCP setup, and License remains linked. A high-contrast line explains that CLI runs supported model experiments locally and Claude MCP sends jobs through a local model bridge. The matrix Input/Weights/Output labels are 14px HTML text instead of scaled SVG text.

Verification at this 03:14 redesign checkpoint: `npm run build -w @alter/web`, `npm run lint`, and `npm test -w @alter/webgpu` passed; the browser suite then passed 24/24 across 4 files. Vite preview returned HTTP 200 for `/alter-ai/`, both direct workbench routes, `llms.txt`, and the Dense guide. Built JS contains the expected headline, npm command, unpublished label, live copy status, collaborator links, high-contrast CLI/MCP purpose line, HTML weight labels, privacy line, and License link; the duplicate CTA and separate matrix note are absent. Static output at that checkpoint totaled 323,065 bytes across 11 files. Vite sizes: landing JS 9.69 kB / 3.49 kB gzip, React 223.18 / 69.22, Workbench 23.18 / 7.41, CSS 20.03 / 5.00, worker 38.27 kB raw, browser engine 1.51 / 0.71.

Changed files: `apps/web/src/pages/Landing.tsx`, `apps/web/src/styles.css`, and `apps/web/src/components/WeightMatrixIllustration.tsx`. Pixel-level visual comparison was not run because Computer Use had been stopped with Escape and Playwright is not installed. This build was not deployed; root owns site integration and deployment.

## Final verification status — 2026-12-18 03:27 UTC

The 323,065-byte measurement above predates subsequent source edits. The 03:47 integrated build measured 323,040 bytes across 11 files; WebGPU reliability/config tests passed 30/30, and WebGPU/web builds passed. A later review found two races: overlapping inspections may install stale models, and tensor-stat reads may complete after unload. Root is fixing both; rerun browser tests/build and remeasure before release. The redesign has not been deployed. The live site remains on `TaxCollector23/ranganbalaji` commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`, with deployment refresh and live checks pending. Manual selected-file and browser-download UI remains unverified.
