# Test results

## Final integration verification — 2026-12-19

- `npm run build` — passed for shared, SDK, WebGPU, web, and MCP.
- `npm test` — 76 passed: 15 contract, 3 research-runner, 4 CLI, 35 browser/WebGPU, and 19 MCP tests; no failures or skips.
- `npm run lint` — passed.
- `py -3 -m pytest -q tests/native` — 98 passed; no skips.
- `py -3 -m compileall -q packages/engine/src tests/native` and `git diff --check` — passed.
- Python 3.14 wheel/sdist build, clean wheel installation, `alter-engine --help`, npm pack dry run, local npm tarball install, and local CLI version check — passed; nothing was published.
- Order-balanced real GPT-2 scan — 96 examples, 16 groups, 192/192 cells, 2,304 forward passes, 0 missing cells/warnings; runner wall time 250,091 ms.
- Independent Hugging Face/PyTorch CPU calculation matched the selected layer-0/head-0 baseline, ablated value, and delta exactly.
- Source push and the updated Vercel deployment/live route checks are pending; Render MCP is blocked by absent service credentials and production API-key configuration.

## Previous worker-race verification — 2026-12-18 (superseded)

Root's latest worker-race tree passed:

- `npm test` — 70 passed: contracts 12, CLI 4, browser/WebGPU 35, MCP 19; zero failures or skips.
- `npm run build` — passed; Vite reported the empty contracts chunk and generated the workbench route.
- `npm run lint` — passed with no warnings.
- Native `py -3 -m pytest -q tests/native` — 54 passed (the 03:47 run completed in 3.80 seconds; root confirmed the result remains valid).
- `npm audit --json` — 0 vulnerabilities (262 dependencies), as confirmed in the integrated run.
- Final web distribution — 323,443 bytes across 11 files.

The two races found after the 03:47 run are fixed and covered: overlapping model inspections cannot install stale state, and tensor-stat work is canceled/guarded on unload. The real pretrained GPT-2 MCP E2E and native results remain valid from the previous stable run, as confirmed by root. The redesigned static site is deployed at `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`; both Vercel deployments succeeded, and live landing/workbench/docs/`llms.txt` plus all seven assets returned HTTP 200. Private source commit `1df9843808284d2f58c963b0f915ce813f5982a8` is pushed; CI run `50222350473` passed JavaScript and native jobs, including Ruff and all 54 native tests. The previous run failed because a test globally monkeypatched `os.fstat`, disrupting pytest on Linux. The fix isolated the `fstat` binding and changed the test to patch that binding.

## Integrated verification checkpoint — 2026-12-18 03:47 UTC (passed; superseded by worker-race fixes below)

Root's full verification matrix reported:

- `npm test` — 65 passed, 0 failed, 0 skipped, 0 todo: contracts 12, CLI 4, browser/WebGPU 30 across four files, MCP 19.
- `npm run build` — passed across shared, SDK, WebGPU, web, and MCP; static workbench entry was created. Vite reported an empty 0-byte contracts chunk.
- `npm run lint` — exit 0 with one warning: unused `queued` at `tests/mcp/service.test.mjs:295:9`.
- `npm audit --json` — 0 vulnerabilities across 262 dependencies.
- `py -3 -m pytest -q tests/native` — 54 passed in 3.80 seconds.
- `ruff check packages/engine tests/native` — not run because the Ruff executable was unavailable on `PATH`; the Python module was also unavailable in the earlier focused check.
- `node --check scripts/verify-mcp-engine-e2e.mjs` — passed. `node scripts/verify-mcp-engine-e2e.mjs` passed with the cached pinned pretrained GPT-2 checkpoint through official MCP SDK client, local Streamable HTTP service/bridge, Python engine, artifact export, and CLI verification. Baseline logit difference 2.7228546142578125; modified 2.7230606079101562; delta +0.00020599365234375; target token ID 6342, negative token ID 3576.
- Web distribution — 323,040 bytes across 11 files. Fresh preview returned HTTP 200 for `/alter-ai/` and `/alter-ai/workbench/`.

After this matrix completed, an independent review found two browser races: overlapping inspections may install stale models, and tensor-stat reads may complete after unload. Root is fixing these; rerun browser/full verification and rebuild before release. The 323,040-byte bundle is a pre-fix checkpoint, and the redesigned page is not deployed.

## Focused follow-up verification — 2026-12-18 03:32 UTC

The following commands were run by root after the final contract, MCP scan, and tensor-statistics seed fixes:

- `node --test tests/contracts/contracts.test.mjs` — 10 passed. Targeted artifact ID, metric aggregate, and modified-example alignment validation regressions passed.
- `npm test -w @alter/mcp` — 18 passed. The workspace test script builds MCP, then runs `tests/mcp/*.test.mjs`; scan baseline/metric, signed and relative changes, and candidate consistency regressions passed.
- `py -3 -m pytest -q tests/native` — 54 passed, including the negative tensor-statistics seed regression.
- `py -3 -m ruff check packages/engine tests/native` could not run: the `ruff` Python module and command-line executable are unavailable in the configured environment.

These are focused checks, not the full integration matrix. Root `npm test`, build, lint, audit, final browser test confirmation, and final bundle measurement remain pending. Do not treat prior browser counts or intermediate bundle sizes as final. The redesign has not been deployed; the live route remains on commit `a5d3436d2069aa0073e919e30eb178051f80a7e0`.

A later security recheck found six additional shared-contract edge cases not represented by these 10 contract tests: candidate intervention shape/required metrics, tensor-name length, cross-entropy subnormal parity, strict date handling, specification root extras, and deeper nested extras/model-ID binding. Security owns the follow-up; keep contract acceptance open until those regressions pass.

## Focused web reliability/config verification — 2026-12-18 03:39 UTC

Root reports the web reliability/config suite passed 30/30 tests across four files. The workspace commands are `npm test -w @alter/webgpu`, `npm run build -w @alter/webgpu`, and `npm run build -w @alter/web`; the WebGPU and web builds passed. Focused oxlint also passed, but the exact command/path list was not retained and is not reconstructed here.

This focused result does not replace the pending root `npm test`, `npm run build`, `npm run lint`, or `npm audit` matrix. Final bundle size and redesign deployment/live checks remain pending.

## Earlier component snapshot — 2026-12-18 03:11 UTC (superseded)

Updated component results after the metric and reversible-mask changes:

- Shared contracts: 9 passed.
- CLI: 4 passed.
- Browser/WebGPU: 24 passed.
- MCP: 17 passed.
- JavaScript component total: 54 tests.
- Native Python suite: 50 passed after the relative-change fix.
- Ruff checks passed.
- Security follow-up: native bounded metadata reads and browser duplicate-key rejection passed targeted tests.
- Shared numerical parity fixture: browser test file 8/8 and native PyTorch parity 1/1. The browser uses a mocked adapter.
- Root npm test/build/lint/audit are still pending on the fully integrated revision. The new pretrained MCP bridge E2E passed (details below).

A new offline CPU run on pinned pretrained openai-community/gpt2 used weight-masking on transformer.h.0.mlp.c_fc.weight, flat index 0, mask value 0, and logit-difference for Paris vs London. Baseline: 2.7228546142578125; modified: 2.7230606079101562; delta: +0.00020599365234375; target-probability delta: +0.000016201287508014; elapsed time: 3365.057 ms. Artifact e85133ed-242f-417d-81fb-af510ba7ff97.alter passed experiment verify. model.safetensors SHA-256 was identical before and after (248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707), confirming that no model file was modified.

The current static site remains deployed at TaxCollector23/ranganbalaji commit a5d3436d2069aa0073e919e30eb178051f80a7e0. Vercel succeeded and live routes/assets returned HTTP 200. The web agent reports final polish fixes and a latest build pass; the root matrix will confirm final browser tests and bundle size. Static deployment, private Alter source push, and CI remain pending.

## Pretrained MCP-to-engine run — 2026-12-18 03:11 UTC

After the regressions were corrected, `node scripts/verify-mcp-engine-e2e.mjs` passed using the pinned pretrained `openai-community/gpt2` checkpoint at commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`. The opt-in script requires `npm run build -w @alter/shared && npm run build -w @alter/mcp` first, then exercises the official MCP SDK, Streamable HTTP service, real local bridge, Python engine, export, and CLI artifact verification. It submitted weight masking on `transformer.h.0.mlp.c_fc.weight` at flat index 0 with mask value 0 and logit difference for “Paris” versus “London”.

- Experiment: `5e451e3a-6555-4e61-b959-f488aa93dab0`
- Artifact: `5e451e3a-6555-4e61-b959-f488aa93dab0.alter`
- Baseline logit difference: 2.7228546142578125
- Modified logit difference: 2.7230606079101562
- Delta: +0.00020599365234375
- CLI artifact verification: `valid: true`; artifact and result experiment IDs matched.

The earlier negative-token, aggregate artifact, weight-masking manifest/doctor, and queued-request metric-binding findings passed in this prior checkpoint. Subsequent review found additional shared TypeScript artifact-validator and MCP scan-output cases; those reported regressions now pass in focused suites (contracts 10/10 and MCP 18/18), and native tests pass 54/54 after the seed fix. The full integrated matrix and web reliability review/tests remain in progress.

## Historical partial verification — 2026-12-18 02:38 UTC (superseded)

At this checkpoint the new reversible weight-masking and metric changes were present, and two native experiment tests still failed. The relative-change fix later resolved those failures; the current component result is 50/50. The previous 42/42 JavaScript and 35/35 native results remain pre-extension baselines.

Targeted changes reported by the security reviewer:

- Native Safetensors parser tests: 25/25.
- Browser/WebGPU tests: 23/23; WebGPU and web builds passed.
- Ruff check passed in an isolated temporary environment.
- Native bounded config/index reads and browser duplicate JSON-key rejection are fixed and have targeted coverage.
- MCP application-level request-rate limiting remains a future hardening item before broad hosted use.

Cross-backend parity fixture added at tests/parity/dense-v1.json is consumed by tests/browser/dense-safetensors.test.ts and tests/native/test_dense_parity.py. The targeted browser file passed 8/8 and the native PyTorch parity test passed 1/1. It compares selected hidden activations, baseline logits, layer-0 scale-to-zero intervention logits, target probability, and delta to CPU golden values at 1e-6 absolute/relative tolerance. The browser uses a mocked GPU adapter; this does not establish physical WebGPU behavior or selected-file UI verification.

At this historical checkpoint the parser fix postdated the deployed route. The route was later redeployed from commit a5d3436d2069aa0073e919e30eb178051f80a7e0; Vercel succeeded and production routes/assets returned HTTP 200. At that time root integrated checks, the new-feature MCP bridge E2E, and final audit were pending; the MCP E2E later passed, as recorded in the 03:11 checkpoint and latest status above.

## Historical baseline integrated checkpoint — 2026-12-18 02:18 UTC (superseded)

The following counts and checks predate the reopened reversible-weight-masking and additional-metric work. They are baseline evidence; rerun after integration before claiming final acceptance.

At 02:18 UTC, the then-current integrated run and a direct native rerun reported:

- npm test: 42/42 (contracts 5, CLI 4, browser/WebGPU 21, MCP 12).
- npm run build: passed.
- npm run lint: passed.
- npm audit: 0 vulnerabilities.
- py -3 -m pytest -q tests/native: 35 passed. Direct rerun at 02:13 UTC completed in 3.55 seconds.
- Strict Codex project configuration validation: passed.
- Python wheel build: 26,960 bytes; SHA-256 4a6124aac491255c31034f4f0bd1418bf1200886c5ffc5c1982a26f79476c802.
- Disposable Windows CLI installation and npm pack dry run: passed; nothing was published.
- Static-site dependency audit: 0 vulnerabilities at the most recent recorded local build checkpoint.
- Ruff is unavailable in the configured Python interpreters, so Python lint was not run.

At that historical checkpoint, the independent MCP-to-native CPU run completed two forwards on a seeded tiny GPT-2-compatible checkpoint. Baseline target probability was 0.23446764051914215; modified was 0.23446059226989746; delta was -0.000007048249244689941. Experiment ID e7efa294-8063-4459-a668-77f4f7bee1ae matched the exported artifact identity e7efa294-8063-4459-a668-77f4f7bee1ae.alter. That MCP integration run used synthetic random weights; a separate pinned pretrained checkpoint run is recorded below.

The browser test's selected-Dense worker path uses synthetic Safetensors/config files and mocked WebGPU, with CPU-reference numerical parity. It does not verify physical-GPU execution or the actual file-picker/download UI. The user stopped Computer Use before those UI checks.
### Pinned pretrained GPT-2 CPU smoke run

The orchestrator downloaded public checkpoint openai-community/gpt2 at commit 607a30d783dfa663caf39e06633721c8d4cfcd7e from its commit-pinned HTTPS endpoint. Hugging Face identifies the checkpoint as pretrained and lists its license as MIT. The local model.safetensors SHA-256 matched the Hub API LFS hash (prefix 248dfc, suffix d3a707). The model remains at %TEMP%\alter-gpt2-openai-community-607a30d and is excluded from the repository.

Inspection reported GPT-2, 137,022,720 parameters, 160 tensors, and 550,959,737 bytes. With TRANSFORMERS_OFFLINE=1 and HF_HUB_OFFLINE=1, the run used one example, two forwards, CPU, prompt “The capital of France is”, target token “ Paris”, and layer-0 MLP-channel-0 ablation. Baseline target probability was 0.03224492073059082; modified was 0.03393387421965599; delta was +0.0016889534890651703; elapsed time was 3432.187 ms. Artifact e25d643f-7294-406b-8aa0-db65b421cde7.alter passed experiment verify.

The run verifies one supported pretrained checkpoint execution path only. It is not a quality/capability benchmark and does not establish CUDA or browser GPU support. The later weight-mask/logit-difference run is recorded in the current component verification above. Exact commands are in docs/testing/verification.md. A separate process sampler recorded 3,823.766 ms engine time, 4,814.91 ms CLI wall time, and a sampled 973,611,008-byte (928.51 MiB) combined working-set peak using 25 ms polling. This one run does not establish performance or hard memory limits; see docs/execution/handoffs/alter-performance-final.md.

An earlier handoff's 34 count was stale; a direct pre-extension rerun confirmed 35. Both 34 and 35 are historical pre-extension counts. At the 02:18 checkpoint they were superseded by the extension's then-failing native tests; the later relative-change fix and current focused 54-test result are recorded above. The earlier 38-test JavaScript checkpoint and intermediate MCP TypeScript import failure were resolved before the extension.

At the 02:18 checkpoint the source had not been pushed to the private GitHub repository, and the production route still needed refresh/live checks. The route was later deployed at commit a5d3436d2069aa0073e919e30eb178051f80a7e0; the redesigned refresh remains pending. Render deployment and npm publication remain deferred.

## Earlier verification checkpoints (historical; superseded where counts differ)

## 2026-12-18

- `npm run build`: passed for `@alter/sdk` and `@alter/shared` at the root workspace checkpoint.
- `node --test tests/contracts/contracts.test.mjs`: 4 passed, 0 failed.
- Python JSON Schema Draft 2020-12 validation of the contract schemas and golden fixtures: reported passed by the contracts agent.
- Vercel discovery: `vercel whoami` and `vercel project ls` failed because `vercel.com/.well-known/openid-configuration` could not be reached.
- Personal-site production build stages passed: `npm run build --prefix ..\ranganbalaji-inspection\web\landing` (Vite 8.4.4) and `node ..\ranganbalaji-inspection\scripts\build-static.mjs`.
- Local static HTTP preview returned 200 for `/alter-ai/`, `/alter-ai/workbench`, `/alter-ai/workbench/`, `/alter-ai/workbench/index.html`, `/alter-ai/llms.txt`, and the landing entry JS, React chunk, and CSS. Total copied Alter static output: 300,209 bytes at this checkpoint.
- `npm audit --prefix ..\ranganbalaji-inspection\web\landing` reported 0 vulnerabilities after updating the scoped Vite and source-map-js lock entries. The personal-site changes are on `feat/alter-ai-static-route`; this is not production verification.

### Historical integrated verification checkpoint

- Independent reviewer ran the integrated JavaScript checks: `npm run build` passed, `npm test` passed 38/38 across contracts (5), CLI (4), browser (17), and MCP (12), and `npm run lint` completed without warnings.
- Independent reviewer ran `python -m pytest -q tests/native`: 29 passed.
- `npm audit` at the monorepo root and `npm audit --prefix ..\ranganbalaji-inspection\web\landing` each reported 0 vulnerabilities. `npm pack --dry-run --workspace @aule-labs/alter` passed.
- Independent disposable Windows installation audit packed the CLI (3.8 kB, 4 files), installed the tarball into a temporary project without publishing, and verified `alter --help` (exit 0), `alter --version` (`0.1.0`, exit 0), and a nonexistent model path returning structured `MODEL_INVALID` with exit 1. The executable used the Windows npm shim and Python source engine. The isolated temporary audit directory could not be removed because the execution environment rejected recursive deletion; it remains under the user temp directory and contains no repository files.
- Web follow-up ran `npm run lint`, shared/WebGPU/web builds, and browser tests 17/17. A worker-path test parses synthetic Safetensors bytes and config, loads selected-weight tensors through the same helper used by `analysis.worker.ts`, executes using a mocked GPU API, and checks numerical output against a CPU reference. The UI's native picker remains unverified in the current desktop session because of an unrelated Windows Security modal; the earlier real-browser WebGPU check exercised the bundled fixture, not a user-selected model.
- Browser app build output measured 316,905 bytes at this checkpoint. Preview HTTP checks returned 200 for landing, workbench with and without trailing slash, `llms.txt`, and the Dense format guide.
- At this checkpoint, independent audit found a native operation-deadline gap: a final slow forward pass could finish after `maxOperationMs` without a post-forward limit check. The targeted implementation and regression test were in progress; the later 35-test native run includes the fix.
- Independent auditor completed a genuine local MCP-to-engine run through the official TypeScript MCP client: the client queued and fetched a local CPU experiment through the bridge, then exported the artifact. A real cross-component defect was found: the MCP job/result used one experiment UUID while the exported artifact kept the native CLI's independent UUID. The bridge result/artifact identity fix and end-to-end regression are in progress.
- At this checkpoint, the same audit found native and browser Safetensors header caps enforced after allocations/JSON parsing. Preflight aggregate header-byte checks and explicit shard/tensor count bounds were still being added; the later parser-hardening result below confirms that work passed targeted tests.
- Browser artifact download immediately revoked its object URL after `anchor.click()`. The web agent is fixing the revocation timing and adding download coverage.

### Historical follow-up integration checkpoint before final fixes

- Browser tests had increased to 21/21 with parser preflight/bounds regressions and deferred artifact URL cleanup. At this historical checkpoint the static build output was 318,653 bytes across 11 files; the later duplicate-key parser build measured 320,782 bytes. Both were superseded by a 323,065-byte redesign build, which also predates subsequent edits; the final bundle size remains pending.
- A root `npm test` at this checkpoint passed contracts (5), CLI (4), and browser (21), then stopped at MCP TypeScript build error `TS2304: Cannot find name 'ExperimentArtifact'` in `services/mcp/src/bridge.ts`. A later patch resolved the import; the focused and integrated results above supersede this failure.
- At this checkpoint, review work was still in progress on per-header parser bounds, post-forward timeout enforcement, Python artifact validation, and bridge artifact identity. Later targeted tests addressed those areas; the current follow-up contract edge cases are listed at the top of this document.

### Historical post-audit verification — 2026-12-18 02:18 UTC (superseded)

- `py -3 -m pytest -q tests/native` — 35 passed. This includes deterministic mocked slow-final-forward and scan-overrun timeout regressions, Safetensors aggregate/per-header preflight and shard/tensor cap adversarial cases, full Python artifact-contract negative boundaries, and the existing local tiny GPT-2 execution tests.
- `npm test` — 42 passed across contracts (5), CLI (4), browser/WebGPU (21), and MCP (12). The MCP protocol integration exercises artifact rebinding from a distinct native UUID to the queued MCP experiment UUID and verifies retrieval/export.
- `npm run build` — passed for shared, SDK, WebGPU, web/Vite, workbench route generation, and MCP TypeScript.
- `npm run lint` — passed with no warnings.
- `npm --workspace services/mcp test` — passed 12/12 after the bridge artifact-ID correction.
- Ruff was not available in the Python 3.14 or 3.11 interpreters (`No module named ruff`); Python code was exercised by the 35 passing native tests.

At this historical checkpoint, the Safetensors parser checked shard prefixes before JSON header reads, with a 16 MiB per-header cap, 32 MiB combined header cap, 128-shard cap, and 50,000-tensor cap. Native run/scan deadlines were checked after forwards and candidate runs; Python artifact verification checked canonical schema fields, bounds, timestamp validity, measured-metric consistency, and artifact/result identity. The MCP bridge rebound native artifacts to queued job identity before posting. Newer shared TypeScript validation gaps are tracked in the current checkpoint above.

These checks were local repository verification only. Later, the production route was deployed and live route checks passed for commit a5d3436d2069aa0073e919e30eb178051f80a7e0. The redesigned route still awaits deployment and live checks.

This historical verification was not production verification. The current production and repository-delivery status is summarized in the latest checkpoint at the top of this file.
