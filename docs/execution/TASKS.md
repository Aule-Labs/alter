# Task board

| Task | State | Acceptance / remaining evidence |
| --- | --- | --- |
| Shared contracts and SDK | Integrated tests pass | `npm test` passed 12 contract tests, including all six edge cases from the security recheck. No contract findings from that recheck remain open. |
| Native experiment engine | Integrated tests pass | `py -3 -m pytest -q tests/native` passed 54 in 3.80 seconds, including the negative tensor-statistics seed regression. Pretrained CPU artifact verified. |
| CLI and package | Integrated tests pass | `npm test` reported 4 CLI tests passed. Windows disposable install, wheel build, and npm pack dry run passed; nothing was published. |
| MCP tools, auth, session bridge | Integrated tests and real E2E pass | `npm test` reported 19 MCP tests passed. Pretrained GPT-2 weight masking/logit difference passed through MCP SDK → bridge → engine → artifact verification. Render remains deferred. |
| Browser workbench and shared parity | Integrated tests/build pass | Latest `npm test` reported WebGPU 35/35; full web build passed. The 323,443-byte/11-file bundle is deployed. Physical GPU and selected-file UI remain unverified. |
| Security follow-up | Reviewed regressions pass | Six contract edge cases and two browser races have passing regressions. No high-severity issue in the completed review. Request-rate limiting remains future hardening before broad hosted use. |
| Performance/resource audit | Bundle measured | Final browser distribution is 323,443 bytes/11 files. One pretrained CPU sample is recorded; it is not a benchmark or hard memory guarantee. |
| Product and execution docs | Synced and committed | README, execution records, package docs, and the existing Notion page reflect source commit `1df9843808284d2f58c963b0f915ce813f5982a8`, passing CI run `50222350473`, static deployment commit, and remaining limits. |
| Landing page redesign | Deployed and live checks pass | Site commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c` deployed; Vercel succeeded and live routes/assets returned HTTP 200. |
| Root integrated build/test/lint/audit | Passed after race fixes | `npm test` 70/70, build passed, lint passed without warnings, audit 0/262 deps, native 54. |
| Private GitHub source delivery | Pushed; CI passed | Private repo `Aule-Labs/alter` main is at `1df9843808284d2f58c963b0f915ce813f5982a8`. GitHub Actions run `50222350473` passed both JavaScript and native jobs, including Ruff and all 54 native tests. |
| Static site release | Deployed and verified | `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c`; both Vercel deployments succeeded and live landing/workbench/docs/llms plus all seven assets returned HTTP 200. |

## Explicitly deferred

- Deploying the MCP service to Render.
- Publishing CLI or SDK packages to npm.
- Enabling automatic Render deploy or package publication.
