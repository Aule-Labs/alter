# Alter execution status

## Current integrated worktree — 2026-12-26

Branch `codex/full-product-2026-12-26` is based on `origin/main` in an
isolated worktree; the original dirty checkout was left untouched. The
worktree includes a bounded GPT-2 CPU optimizer through the engine, SDK, CLI,
and MCP. The CLI and MCP can export an accepted GPT-2 result as a new
Safetensors checkpoint, preserve the source, write an exact-input history
sidecar, reload the output, and check logits against the intervention stack.

One pinned public run passed its configured held-out correct-answer-marker
probability gate on 80 WinoGrande examples: `0.0115215455` to `0.0202296320`,
an absolute lift of `+0.0087080865`. The one-sided paired sign-flip result was
`p = 0.0002440810`; the one-sided bootstrap lower bound was `+0.0056169138`.
An 18-row ARC validation regression set passed its `0.02` maximum-worsening
limit. Exact same-sample replication matched the interventions, metrics,
history fingerprint, and exported Safetensors hash. A separate answer-accuracy
check found no change: 50/80 WinoGrande and 4/18 ARC answers were correct both
before and after. The `+0.001` gate was chosen after a pilot. These results do
not establish better answer accuracy, reasoning, factuality, or calibration.

The browser Workbench has a local GPT-2 CPU forward/score comparison with one
residual-scale change. It does not call the native multi-iteration optimizer
or export GPT-2. The browser Dense v1 optimizer/export stays on WebGPU under a
512 MiB Alter-owned allocation cap. The GPT-2 browser path has an estimated
1 GiB CPU allocation cap and does not allocate GPU buffers. Landing and
Workbench copy and screenshots were revised, and the requested small gray
disclaimer strips were removed.

The native CLI can restore the exact original checkpoint into a new directory
after verifying the source, optimized checkpoint, and accepted history chain.
A pinned pretrained export was restored and the restored directory then
loaded in the standalone GPT-2 sequence evaluator. Removing one intervention
and reevaluating the shortened stack remains unsupported.

Integrated verification:

- `env PATH=/tmp/alter-full-product-py-env/bin:$PATH ALTER_PYTHON=/tmp/alter-full-product-py-env/bin/python npm test` — 203 passed, 0 failed, 2 optional MCP E2Es skipped.
- `PYTHONPATH=packages/engine/src:tests/native /tmp/alter-full-product-py-env/bin/python -m pytest -q tests/native` — 340 passed.
- `npm run build` — shared, SDK, WebGPU, web, and MCP builds passed.
- `npm run lint` — passed without warnings.
- `/tmp/alter-full-product-py-env/bin/ruff check packages/engine/src tests/native scripts/reproduce-gpt2-public-evaluation.py` — passed after the final restore regression.
- `env ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web` — 12 route/viewport/scheme cases passed with axe WCAG 2.0/2.1 A/AA. Dark mode is not implemented.
- Real GPT-2 public-checkpoint MCP optimize/export E2E — 25 passed, 0 failed, 1 optional fixture E2E skipped; it accepted two interventions, used exactly 256 passes, exported/reloaded, and verified logit parity and history hashes.
- Real pretrained restore and separate sequence-evaluator execution passed; the restored GPT-2 produced finite metrics on a user-supplied one-example request.
- Chromium 161 ran the pinned local GPT-2 browser comparison. Tokenizer IDs matched in the tested cases; maximum absolute logit error was `0.0003052` across three reported prompts.
- `git diff --check` passed after the final documentation edits.

The full Definition of Done remains open. A protocol-locked replication, a
Workbench-to-native optimization/export flow, individual-entry undo,
optimizer integration for additional metrics, broader optimization methods,
and all-major-framework coverage remain open.
The experiment replay bundle is in
`docs/research/experiments/2026-12-26-gpt2-public-evaluation/`. The positive
result replayed from a separate clean local clone; request/result hashes,
export-history binding, and the matching checkpoint fingerprint are recorded
in its README and handoff. The commit has not been pushed, so public-repository
reproduction is still open. No deployment or package publication was
performed.

## Current integrated snapshot — 2026-12-23

Source PR [#24](https://github.com/Aule-Labs/alter/pull/24) merged at
`ed48ea0dff04bb063391a2330c310488a7dd3417` from exact head
`a55d68ee51559383230a37d2ceeb3e92be1ccdbe`. GitHub Actions run `51463193697`
passed both JavaScript/build and native engine jobs. The test-count record has
the local counts and commands: 167/167 JavaScript and 279/279 native tests.

Static-site PR
[#9](https://github.com/TaxCollector23/ranganbalaji/pull/9) merged at
`9a032b028a0d58c3294c58cc3335447aa0cfb383` from exact head
`8fa383828fae4653a3fde61fbdcf5ad350c275f6`. Both Vercel project checks passed.
The production routes, crawler responses, and browser evidence are in
[`docs/dev/run-report.md`](../dev/run-report.md).

- Five-workspace build and lint passed without TypeScript/Vite warnings; Ruff
  check and changed-file format check passed. The full-tree format check has
  28 files to reformat and 14 already formatted.
- The 12-case Playwright/axe matrix passed against local static output and
  production. It checked Landing and Workbench at six widths and axe WCAG
  2.0/2.1 A/AA. The synthetic fixture mobile table remained within the 375 px
  viewport.
- Production returned 200 for Landing, Workbench, `llms.txt`, `robots.txt`,
  `sitemap.xml`, and the Dense format guide. GPTBot, OAI-SearchBot, and
  ChatGPT-User received 200 for robots, Landing, and `llms.txt`.
- A separate production Workbench smoke confirmed Diff/Radar/report-loading
  controls and rendered the bundled synthetic Radar report with two tensor
  rows and no page errors. No pretrained model was loaded or run.
- Vercel preview access was protected; its login page was not counted as route
  evidence. Root-site lint and dependency-audit findings are described in the
  release report and do not belong to the configured static Vercel dependency
  path.
- Render MCP and npm package deployment are separate release tracks and were
  not part of this static website release.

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
