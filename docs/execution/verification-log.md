# Verification log

Date: 2026-12-19. This log records commands actually run in the current
workspace. CPU experiments used an already available local GPT-2 checkpoint;
no weights were downloaded by the experiment runners.

## Build, tests, and static checks

| Command | Result |
|---|---|
| `npm run build` | Passed: shared, SDK, WebGPU, web, and MCP TypeScript/Vite builds. |
| `npm test` | Passed: 76 tests total (15 contracts, 3 research-runner, 4 CLI, 35 browser/WebGPU, 19 MCP); 0 failed, 0 skipped. |
| `npm run lint` | Passed (`oxlint apps packages services tests`). |
| `py -3 -m pytest -q tests/native` | Passed: 98 tests; 0 skipped. |
| `py -3 -m compileall -q packages/engine/src tests/native` | Passed. |
| `git diff --check` | Passed. |
| Python wheel and source archive build | Passed with Python 3.14/setuptools backend; wheel 43,828 bytes, sdist 41,717 bytes. |
| Clean Python 3.14 venv wheel installation | Passed; `alter-engine --help` passed. `doctor --json` returned 1 as expected because the intentionally clean venv had no native inference extras. |
| npm package dry-run and local tarball install | Passed; `@aule-labs/alter@0.1.0` installed locally and `alter --version` returned `0.1.0`. No publish was run. |

## Real-checkpoint verification

- `node scripts/verify-mcp-engine-e2e.mjs` — passed through MCP SDK, Streamable
  HTTP, local bridge, native Python engine, artifact export, and CLI artifact
  verification. GPT-2 CPU metric: baseline 2.7228546142578125, modified
  2.7230606079101562, delta +0.00020599365234375.
- `research/001-name-prediction` — completed all 192 layer-0/head-0..11 by
  condition/template/name-group cells for 96 prompts (72 IOI-style task and 24
  explicit-name controls). It used 2,304 forward passes, had no missing cells
  or warnings, and took 250,091 ms runner wall time (232,825.944 ms cumulative
  native scan time). Dataset SHA-256:
  `02383baea5995af79c443ddcfe2e7c999a07222d379f63506c4dba8f14f545b0`.
  Raw JSON and SVG are included with the source; no checkpoint files or paths
  are included.
- Independent direct Hugging Face/PyTorch result for the selected GPT-2
  prompt/layer-0/head-0 exactly matched Alter's float32 CPU baseline, ablation,
  and effect at emitted precision. This is not a claim of parity for other
  model components or devices.
- Real GPT-2 CPU activation patch and two-row dataset experiment completed;
  their outputs passed the shared runtime contract validators.
- Weight SHA-256:
  `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
  The operator supplied the revision string; it was not checked against a Hub
  response. Device was CPU; CUDA and physical browser GPU were not tested.

## Deployment

Source push, static Vercel deployment, and live route checks are pending this
verification checkpoint and will be appended here with exact commits and HTTP
results. Render MCP deployment remains contingent on configured service access
and a production API key shared securely with the local bridge. Package
publication is not part of this task.
