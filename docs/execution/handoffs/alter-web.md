# Alter web handoff

Updated: 2026-12-18 01:54 UTC
Scope: apps/web, packages/webgpu, tests/browser

## Implemented

- Vite serves under /alter-ai/. The build emits a nested workbench/index.html for direct and refreshable /alter-ai/workbench routes.
- Landing copy identifies the GitHub source repository as private for collaborators. Public Docs links point to /alter-ai/llms.txt and the public Dense format guide.
- Safetensors inspection preflights each 8-byte header prefix before reading JSON. Limits are 16 MiB per header and 32 MiB combined, 64 shards, 100,000 tensor entries, and 3,000,000,000 combined selected bytes including config.
- Selected local F32 weights execute only when an explicit alter-dense-safetensors-v1 config validates the exact mapped tensors. The supported subset is 2–8 dense layers with dimensions up to 4,096 and 32 MiB of executable weights and biases. Other architectures remain inspection-only.
- Worker execution supports hidden activation scaling, cancellation, a 120-second deadline, a 512 MiB Alter-owned GPU allocation tracker, and reproducible JSON artifact metadata with a weight fingerprint. Weights remain local.
- Artifact download cleanup is deferred for 60 seconds after the anchor click; failed clicks revoke immediately.

## Verification

- npm test -w @alter/webgpu: 21/21 tests passed across 4 files on Vitest 5.1.2. Coverage includes numerical comparison with a CPU reference, pre-read weight caps, adversarial header/shard/tensor bounds, cancellation, and delayed download URL cleanup.
- Workspace builds for @alter/shared, @alter/sdk, @alter/webgpu, and @alter/web passed. npm run lint passed without warnings.
- Root npm test ran contract tests 5/5, native CLI tests 4/4, and browser tests 21/21, then stopped at the MCP TypeScript build error: TS2304, ExperimentArtifact not found, services/mcp/src/bridge.ts:350.
- The 318,653-byte output was measured before the duplicate-key browser parser fix. The latest rebuild after that fix is 320,782 bytes across 11 files (per the orchestrator); both the earlier 316,905-byte output and 318,653-byte output are superseded.
- Local preview on port 4173 returned HTTP 200 for /alter-ai/, /alter-ai/workbench, /alter-ai/workbench/, /alter-ai/llms.txt, and /alter-ai/dense-safetensors-v1.md.
- The local page and fixture were previously checked in a browser. Actual selected-file UI execution and artifact download were not verified: Computer Use was stopped by the user with Escape, so browser interaction stopped. The download-helper unit test passed; it does not verify browser download behavior.

## Limits and next work

The numerical worker test uses a fake WebGPU adapter and synthetic 385-byte Safetensors weights plus a 557-byte config, not pretrained weights or a physical GPU. No claim is made that an actual selected model completed in the browser. Unsupported architectures, F16/quantized tensors, attention, convolution, and sparse formats remain inspection-only. GPU accounting covers Alter-owned buffers; opaque browser and driver allocations are outside its measurement.

This agent did not deploy the bundle. Integration should resolve the separate MCP compile failure, copy the latest apps/web/dist into the production /alter-ai/ static route, deploy, and verify the live routes and browser file/export flow.

See docs/execution/handoffs/alter-web-local-execution.md for detailed format, bundle, tests, and limitations.

## Landing redesign follow-up

Updated: 2026-12-18 03:14 UTC

Rebuilt the landing page with a blue-first palette and the reference's compact hierarchy: slim navigation, two-column hero, clearly labeled weight-matrix schematic, three unboxed capabilities, three short numbered steps, a data-boundary line, and a resource footer. The duplicate final CTA was removed to match the reference structure. The SVG title and description clarify the schematic is illustrative. Copy and visual assets are original.

The hero shows the planned `npm install -g @aule-labs/alter` command with a keyboard-accessible copy button and a visible “Not published yet” status. Copy success/failure is announced in a separate live status node. A real CLI source setup link, CLI/MCP links, and the repository link are labeled for collaborators. The footer links directly to the Dense guide, labels the Claude MCP setup link, and includes License. A high-contrast line says the CLI runs supported model experiments locally while Claude MCP sends jobs through a local model bridge. The data boundary states that browser files stay on-device and MCP sends experiment inputs/results to the configured service.

Files: `apps/web/src/pages/Landing.tsx`, `apps/web/src/styles.css`, `apps/web/src/components/WeightMatrixIllustration.tsx`.

- `npm run build -w @alter/web` — passed with Vite 6.4.6.
- `npm run lint` — passed.
- `npm test -w @alter/webgpu` — 24/24 passed across 4 files.
- The matrix stage labels are 14px HTML text below the SVG so they remain readable on narrow screens. The SVG title/description retain the illustrative caveat without a second visible note. Removed unused landing CSS (`counter-reset`, the empty section-heading paragraph rule, and `--site-muted`).
- Local Vite preview on port 4175 returned HTTP 200 for `/alter-ai/`, `/alter-ai/workbench`, `/alter-ai/workbench/`, `/alter-ai/llms.txt`, and `/alter-ai/dense-safetensors-v1.md`. Built JS checks found the CLI/MCP purpose line, direct Dense guide footer, Claude MCP link label, planned command, unpublished status, copy status strings, HTML matrix labels, privacy line, and License; it did not include the removed final CTA.
- Final static output measured 323,065 bytes across 11 files. Vite reported CSS 20.03 kB / 5.00 kB gzip, landing entry 9.69 / 3.49, Workbench 23.18 / 7.41, worker 38.27 kB raw, React 223.18 / 69.22, and browser engine 1.51 / 0.71.

No pixel-level visual comparison was run: Computer Use had been stopped by the user with Escape, and `npm ls playwright @playwright/test --all` found no installed viewport test harness. This agent did not deploy the bundle; root owns integration and deployment.

## Final verification status — 2026-12-18 03:27 UTC

The 323,065-byte figure above is from the 03:14 build and predates subsequent landing edits. Root later reported WebGPU reliability/config tests 30/30 across four files and passing WebGPU/web builds. The 03:47 integrated build measured 323,040 bytes across 11 files, but this size predates two newly found races: overlapping inspections can install stale models, and tensor-stat reads can complete after unload. Root is fixing those; rerun browser tests/build and remeasure before deployment. The live site remains on commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`. Selected-file picker/download UI and physical browser GPU remain unverified.
