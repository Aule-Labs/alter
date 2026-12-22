# Alter execution status

## Current integrated snapshot — 2026-12-22

Source PR #20 merged as `af3e7f322196331e8edec21fdd15c3b5ba1e8c67` from exact head `4bfd0c188cb78a7cf8457bc1e74f6e8443c7e826`. Both required jobs passed on GitHub Actions run `51139845215`. Its tree matches the locally tested source tree recorded in [`docs/dev/test-counts.md`](../dev/test-counts.md).

Static-site PR #8 merged as `17780faa38af0c96eebddfe63f174775ed1fbcc5`. It deploys the Workbench bundle built from source tree `81560d8dcf886bbff028585897108009ae912068` and the Head 10 qualifier. Production route, crawler, content, and Playwright/axe evidence is in [`docs/dev/run-report.md`](../dev/run-report.md).

- Five-workspace build: passed without TypeScript or Vite warnings.
- JavaScript tests: 149/149; native pytest: 218/218; lint, Ruff check/format, and whitespace checks passed on the count-source tree.
- Playwright/axe: 12 Landing/Workbench route-width cases passed locally against the exact static bundle and again against production. Both runs found no WCAG A/AA violations, overflow, clipped controls, page errors, or external requests. Headless Chromium had no WebGPU adapter; the fixed matmul/prefill probe was unavailable.
- Both Vercel preview checks passed, but preview requests returned the deployment-protection login page, so those responses do not count as preview route verification. The production route and browser checks passed after merge.
- Render MCP and npm package deployment are separate and were not part of the static website release. Unsupported or unverified execution boundaries remain in the capability matrix.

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
