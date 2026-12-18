# Alter execution status

Updated 2026-12-18 04:13 UTC. The final local matrix passed `npm test` 70/70 (contracts 12, CLI 4, browser/WebGPU 35, MCP 19), native pytest 54/54, build, and lint; `npm audit` reported 0 vulnerabilities across 262 dependencies. The six shared-contract edge cases and browser races have test coverage. The final `apps/web/dist` measured 323,443 bytes across 11 files. The redesigned site deployed at `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`; both Vercel deployments succeeded and live routes/assets returned HTTP 200. Private Alter source commit `1df9843808284d2f58c963b0f915ce813f5982a8` is pushed; GitHub CI run `50222350473` passed both JavaScript and native jobs, including Ruff and 54 native tests. An earlier CI attempt failed because a test globally monkeypatched `os.fstat`; the isolated seam fix is included in the pushed commit.

## Repository

- Workspace: C:\Users\Rangan Balaji\Desktop\Code\Alter AI
- Local branch: main; origin is https://github.com/Aule-Labs/alter.
- GitHub visibility is verified private. Source commit `1df9843808284d2f58c963b0f915ce813f5982a8` is pushed to `Aule-Labs/alter` main; CI run `50222350473` passed.
- The pretrained GPT-2 checkpoint and generated artifacts remain outside the repository.

## Component status

| Component | State | Current verified evidence / limits |
| --- | --- | --- |
| Native engine | Integrated tests pass | `py -3 -m pytest -q tests/native` passed 54 tests in 3.80 seconds, including the negative statistics-seed rejection. The pinned pretrained GPT-2 CPU weight-mask/logit-difference artifact verified and model SHA-256 was unchanged. CUDA remains unverified. |
| Shared contracts and SDK | Integrated tests pass | Root `npm test` reported 12 contract tests passing. The six security-recheck edge cases (candidate shape/required metrics, tensor-name length, CE subnormal parity, strict dates, root extras, nested extras/model-ID binding) were fixed and covered. |
| CLI and package | Integrated tests pass | Root `npm test` reported 4 CLI tests passing. Windows disposable installation, wheel, and npm pack dry run passed; nothing was published. |
| MCP service and bridge | Integrated tests and pretrained E2E pass | Root `npm test` reported 19 MCP tests passing. `node scripts/verify-mcp-engine-e2e.mjs` passed the pretrained GPT-2 weight-mask/logit-difference run through MCP SDK, Streamable HTTP, local bridge, Python engine, export, and CLI artifact verification. |
| Browser workbench | Post-race integrated tests/build pass | `npm test` passed 35 browser/WebGPU tests across four files; WebGPU and web builds passed. Final dist is 323,443 bytes across 11 files. Physical GPU and selected-file picker/download remain unverified. |
| Security | Focused and integrated regressions pass | The six contract edge cases and both browser races have passing tests. No high-severity issue was found in the completed review. MCP request-rate limiting remains future hardening before broad hosted use. |
| Performance | Single-run sample; final bundle measured | Current build is 323,443 bytes/11 files. One pretrained CPU sample measured 3,823.766 ms engine, 4,814.91 ms CLI wall, and 973,611,008 bytes (928.51 MiB) sampled process-tree working set; see handoffs/alter-performance-final.md. This is not a benchmark or hard memory limit. |
| Documentation and CI | Source pushed; CI passed | Private source commit `1df9843808284d2f58c963b0f915ce813f5982a8` is on `Aule-Labs/alter` main; GitHub Actions run `50222350473` passed both JavaScript and native jobs, including Ruff and 54 native tests. |

## Regression and end-to-end evidence

After the two browser race fixes, root's latest integrated `npm test` passed 70/70 with no skips: contracts 12, CLI 4, browser/WebGPU 35, and MCP 19. Native pytest passed 54/54. `npm run build` passed; `npm run lint` passed without warnings. `npm audit --json` reported 0 vulnerabilities across 262 dependencies. Ruff's Python module and executable were unavailable locally; CI run `50222350473` passed Ruff and both workflow jobs. Final web distribution is 323,443 bytes across 11 files.

The real pretrained run used `openai-community/gpt2` commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`, with reversible masking of `transformer.h.0.mlp.c_fc.weight` at flat index 0 and logit difference for `Paris` vs `London`. Experiment `5e451e3a-6555-4e61-b959-f488aa93dab0` exported artifact `5e451e3a-6555-4e61-b959-f488aa93dab0.alter`; CLI verification returned valid with matching experiment/artifact IDs. Baseline 2.7228546142578125, modified 2.7230606079101562, delta +0.00020599365234375. The exact script is `node scripts/verify-mcp-engine-e2e.mjs` from the repo root (after building shared and MCP).

This is one successful path, not broad model validation. The E2E used the cached pinned GPT-2 checkpoint and passed artifact export and CLI verification; the reported logit-difference baseline was 2.7228546142578125, modified value 2.7230606079101562, delta +0.00020599365234375. Web bundle and live route evidence are recorded in the current verification checkpoint. The redesign is deployed at commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`; the actual picker/download UI remains unverified because the user stopped Computer Use.
## Earlier component checkpoint (superseded)

The 03:11 snapshot was contracts 9/9, CLI 4/4, browser/WebGPU 24/24, MCP 17/17, and native 50. It predates the latest focused fixes and is not final acceptance. Strict Codex configuration, wheel build, disposable Windows CLI install, and npm pack dry run passed at earlier checkpoints.

## Pretrained GPT-2 evidence

Checkpoint: openai-community/gpt2 at commit 607a30d783dfa663caf39e06633721c8d4cfcd7e; 137,022,720 parameters, 160 tensors, 550,959,737 bytes. The pinned model.safetensors SHA-256 matched the Hugging Face Hub LFS hash and stayed identical before/after the masked run. Model files remain under the OS temp directory.

A plain CPU MLP-channel ablation run verified target probability 0.03224492073059082 → 0.03393387421965599 (delta +0.0016889534890651703); artifact e25d643f-7294-406b-8aa0-db65b421cde7.alter passed verification.

A second offline CPU run used weight-masking on transformer.h.0.mlp.c_fc.weight flat index 0 with mask value 0, and logit difference for Paris vs London. Baseline 2.7228546142578125; modified 2.7230606079101562; delta +0.00020599365234375; probability delta +0.000016201287508014; elapsed 3365.057 ms. Artifact e85133ed-242f-417d-81fb-af510ba7ff97.alter passed verification. This is one bounded behavior measurement, not a broad capability or quality benchmark.

## Deployment and release

- Redesigned static route deployed in `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`. Both Vercel deployments succeeded; live landing, workbench routes, documentation, `llms.txt`, and all seven assets returned HTTP 200.
- The deployed bundle includes the duplicate-key browser parser fix and private-source copy.
- The deployed browser bundle is 323,443 bytes across 11 files.
- The Alter source remains private and is pushed at commit `1df9843808284d2f58c963b0f915ce813f5982a8`; CI run `50222350473` passed.
- Render deployment and npm publication are explicitly deferred.

## Model settings and quota

The runtime lists GPT-6 Luna reasoning levels low, medium, high, and max; xhigh is not listed. Max is the highest listed effort. Effective per-agent settings are not exposed.

At 2026-12-18T03:47:42Z, `limitcheck status --json` showed 17% remaining in the 5-hour window (reset 05:29:55Z) and 66% in the weekly window (reset 2026-12-22T23:01:27Z). `handoff.required` was false; no handoff file was needed.

## Remaining steps

No implementation, test, CI, or authorized deployment step remains. Render and npm publication are explicitly deferred. Manual selected-file picker/download and physical browser GPU checks remain unverified because the user stopped Computer Use.
