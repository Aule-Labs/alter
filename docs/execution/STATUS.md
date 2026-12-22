# Alter execution status

## Current integrated snapshot — 2026-12-22

The source integration tree at `5dbe62f0906016c93e4828acaaaa466b8500c57d` passed the full local matrix. The canonical counts, exact commands, test grouping, and headless browser limitations are in [`docs/dev/test-counts.md`](../dev/test-counts.md); the release sequence is in [`docs/dev/run-report.md`](../dev/run-report.md).

- Five-workspace `npm run build`: passed without TypeScript or Vite warnings.
- `npm test`: 149/149 (contracts/research 33, CLI 5, WebGPU 89, web guide 3, MCP 19).
- Native pytest: 218/218; Ruff check and format check passed; `npm run lint` passed; `git diff --check` passed.
- Playwright/axe: 12 Landing/Workbench route-width cases passed with no WCAG A/AA violations, overflow, clipped controls, runtime errors, or external requests. Headless Chromium had no WebGPU adapter; the fixed matmul/prefill probe was unavailable.
- PRs #9, #11, #14, #16, #18, and #19 are merged. Source PR #20 is open at `6da7c6735874100140cc32cec1c2ae4c7894f96c`; both required checks passed on exact-head run `51137572958`. The static-site Head 10 correction still needs a Vercel preview and production verification.
- No Render MCP service or npm package deployment is included. Pretrained Llama/Mistral/Qwen2/GPT-NeoX/Pythia inference, CUDA, physical WebGPU execution, MLX, and browser transformer interventions remain unsupported or unverified as specified in the capability matrix.

## Historical frontend integration snapshot — 2026-12-21

Updated 2026-12-21 after final frontend integration checks and site deployment.

## Verified in this workspace

- `npm run build` passed for shared contracts, SDK, WebGPU, web workbench, and MCP.
- `npm test` passed 76/76: 15 shared-contract tests, 3 research-runner tests, 4 CLI tests, 35 browser/WebGPU tests, and 19 MCP tests.
- `py -3 -m pytest -q tests/native` passed 98/98 with no skips.
- `npm run lint`, `py -3 -m compileall -q packages/engine/src tests/native`, and `git diff --check` passed.
- `node scripts/verify-mcp-engine-e2e.mjs` passed on the cached local GPT-2 checkpoint. The MCP-to-bridge-to-engine experiment exported an artifact and `alter experiment verify` accepted it. Baseline logit difference was 2.7228546142578125; modified was 2.7230606079101562; delta was +0.00020599365234375.
- The deterministic dataset contains 72 IOI-style task prompts and 24 balanced explicit-name control prompts. The full real GPT-2 CPU scan completed 192/192 layer/head-by-group cells for all 96 examples using 2,304 forward passes, with no warnings or missing cells. Runner wall time was 250,091 ms; cumulative native scan time was 232,825.944 ms. The raw JSON, measured SVG, and summary are included with the source.
- The independent direct Hugging Face/PyTorch calculation matched Alter exactly for the selected layer-0/head-0 baseline and ablation on the same prompt and checkpoint. This verifies one selected comparison only.
- A real GPT-2 CPU activation-patching run and a two-row dataset experiment completed; their outputs passed the shared runtime validators.
- The scan records a local weight-file SHA-256 and manifest fingerprint, not the local filesystem path. The model revision string is operator-supplied metadata and was not checked against the Hub.
- The web workbench production bundle builds. Physical GPU behavior and a browser-selected model-file run have not been verified.
- Final Python wheel (43,828 bytes) and source archive (41,717 bytes) builds passed; a clean Python 3.14 venv installed the wheel and ran `alter-engine --help`. Its `doctor --json` returned the expected exit 1 because inference extras were deliberately absent. Earlier npm pack dry-run and local tarball installation passed; no package was published.

## Deployment state

- The source repository is public at [Aule-Labs/alter](https://github.com/Aule-Labs/alter). Stacked frontend PRs #1–#5 are merged to their dependency branches; final integration PR #6 carries them into `main`.
- The static site is hosted at [rangan.xyz/alter-ai](https://rangan.xyz/alter-ai/). Site PRs #5 and #6 are merged; production serves the refreshed bundle, generated guide, and allow-all root robots policy.
- The Render MCP service is not deployed. `render.yaml` has automatic deploy disabled; deployment requires configured Render service access and a production `ALTER_MCP_API_KEY` shared securely with the local bridge. Neither a configured service nor deploy credentials were available in this workspace check.
- npm packages were not published.

## Support boundaries

- Native pretrained execution is verified for GPT-2 on CPU. CUDA has not been tested.
- GPT-NeoX/Pythia and Llama-family native execution remain unsupported. Browser transformer interventions remain unsupported; the browser workbench inspects compatible Safetensors files only.
- The research scan is exploratory, has no multiple-comparison correction, and does not establish a complete circuit or general mechanism.

Command-by-command verification and deployment outcomes are recorded in `docs/execution/verification-log.md`.

## Web LLM-readable product guide — 2026-12-21

- `npm test --workspace @alter/web`: passed, 2/2 generator tests.
- `npm run build`: passed for shared, SDK, WebGPU, web, and MCP workspaces. The
  web prebuild generated `public/llms.txt`; TypeScript and Vite emitted no
  warnings; the workbench static entry was created.
- `npm run lint`: passed.
- Plain `npm test` initially selected system Python 3.9 and failed two
  Python-dependent CLI/MCP tests because `typing.Self` is unavailable there.
  With the existing native venv first on `PATH`, `env
  PATH=/tmp/alter-py-env/bin:$PATH npm test` passed all 83/83 tests across
  contract/research (18), CLI (4), browser/WebGPU (40), web guide (2), and MCP
  (19).
- `env PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python
  -m pytest -q tests/native`: passed 98/98.
- Vite preview on port 4187 returned HTTP 200 for `/alter-ai/` and
  `/alter-ai/workbench/`; `/alter-ai/llms.txt` served the generated guide.
- The generated guide and footer button are deployed from the personal-site
  repository. Production landing, Workbench, guide, and robots routes returned
  HTTP 200, and direct checks with GPTBot, OAI-SearchBot, and ChatGPT-User
  returned HTTP 200. The connected search tool still refuses to open the site.

## Final source integration — 2026-12-21

- `git diff --check` passed after merging the latest stacked source heads.
- `env PATH=/tmp/alter-py-env/bin:$PATH npm run build`: passed all five
  workspaces; TypeScript and Vite emitted no warnings.
- `env PATH=/tmp/alter-py-env/bin:$PATH npm test`: passed 83/83 (contracts and
  research 18, CLI 4, WebGPU 40, LLM guide 2, MCP 19).
- `env PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python
  -m pytest -q tests/native`: passed 98/98.
- Final integration PR #6 targets `main` and includes the complete stacked UI,
  guide, and documentation changes.
