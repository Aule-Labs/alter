# Runtime-aware Workbench memo

Date: 2026-12-22 UTC  
Branch: `codex/runtime-web-ui`  
Current parent dependencies: device probe commits through `0fbabea`, combined benchmark `080b264` (source `529c13c`), metadata API `0c85756` (source `278da0a`), metadata memo `14f26d9` (source `6dcd705`), metadata security hardening `ddbc199` (source `afff48a`), and deadline finalization `82301d8` (source `bd10bb3`). No UI PR has been opened; the coordinator will rebase after prerequisite branches land.

## Change

The Workbench obtains a source-tagged WebGPU probe and shows adapter information, WebGPU specification defaults, per-resource limits, and the fixed combined benchmark. It does not represent per-buffer limits as total VRAM. `runWebGpuBenchmark(device, probe)` reports the default 64×64 F32 matrix GFLOP/s and a 16-token fixed-seed tiny causal reference-model prefill tokens/s. The UI displays both values with their source tags and says they do not predict the selected model's speed.

When a config is selected, the worker returns the shared `ModelReport` and `estimateModelMemory` result. The estimate reports weight, KV cache, activation, hook, and overhead terms for batch size 1 and up to 128 context tokens. Unknown terms remain unknown. A supported Dense v1 model still receives an unknown fit verdict when WebGPU has no total memory budget; other models remain metadata-only in this browser.

The 3,000,000,000-byte limit no longer blocks header-only Tier 0 metadata. Above the cap, a valid `config.json` is required and multi-shard selection also requires `model.safetensors.index.json`. The worker reads the config and bounded Safetensors headers, returns `MODEL_METADATA_ONLY`, and does not install tensors for payload sampling or Dense execution. A worker regression test uses a synthetic Blob larger than 3 GB whose whole-file `arrayBuffer()` throws; its metadata report succeeds, no payload is read, and a subsequent selected-model execution request is rejected. The fixed cap name and current value remain visible under **Current safety guards**. The existing visually-hidden native input and bundled fixture action remain in the UI.

## Verification

- `npm ci` — passed in the isolated `/tmp/alter-runtime-web` worktree; installed 192 packages and reported 0 vulnerabilities. npm warned that `esbuild` and `fsevents` install scripts are not on the local script allowlist; the build passed without manually approving scripts.
- `npm run build` — passed across shared, SDK, WebGPU, web, and MCP workspaces; TypeScript and Vite emitted no warnings.
- `npm test -w @alter/webgpu` — passed, 12 files and 83 tests. Includes metadata-only inspection above 3 GB, bounded header-range reads, payload-read prevention, disabled selected-model execution, worker source tags, metadata-reader finalization deadlines, combined matmul/prefill benchmark behavior, and model estimate/report response coverage.
- `npm test -w @alter/web` — passed, 2 tests.
- `npm run lint` — passed with one existing warning at `tests/browser/device-benchmark.test.ts:4` (`GPUBufferLike` imported but unused). Device agent owns the warning.
- `ALTER_BROWSER_CHANNEL=chrome npm run test:browser -w @alter/web` — passed in Chrome 159.0.8154.113. Both Landing and Workbench passed at 320, 375, 768, 1024, 1280, and 1920 px: 12 route/viewport cases, light mode only. Axe WCAG 2.0/2.1 A/AA reported zero violations. The check found no horizontal overflow, clipped controls, page errors, or external requests; it confirmed the native model input is hidden and the bundled fixture action is present. Runtime source tags rendered; the browser measured the fixed matmul and prefill rates and the check required GFLOP/s and tokens/s in the completed report.
- `git diff --check` — passed.

One intermediate worker test assertion expected a comma-formatted 3 GB string while the response correctly used the exact byte count. The assertion was corrected to match the response wording, and the full WebGPU suite passed afterward. A first direct WebGPU build ran before building the newly added shared package declarations and failed on stale `@alter/shared/dist`; the full workspace build subsequently passed in dependency order.

## Limitations and next action

The browser API reports per-resource limits and cannot establish total free GPU memory. The headless Chrome adapter may be software; the visual test is not evidence of physical GPU behavior or performance. This static Workbench does not query the native runner, system RAM, CUDA, or MPS. Large-model metadata requires a selected config and bounded headers; it does not enable tensor browsing, payload statistics, or execution above the 3 GB browser execution cap. A browser with unavailable adapter limits can return unknown benchmark rates. The coordinator will review and rebase this branch after the prerequisite branches land.
