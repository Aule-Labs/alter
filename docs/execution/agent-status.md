# Agent status

Updated 2026-12-18 04:13 UTC. The integrated source is pushed to the private `Aule-Labs/alter` repository at commit `1df9843808284d2f58c963b0f915ce813f5982a8`. The previous CI attempt exposed a Linux-only test isolation failure; the `os.fstat` test seam is now isolated. GitHub Actions run `50222350473` passed both JavaScript and native jobs, including Ruff and all 54 native tests. Requested xhigh is not available in the runtime menu; max is the highest listed Luna effort. Effective per-agent settings are not exposed.

| Workstream | State | Verified result / remaining limit |
| --- | --- | --- |
| Shared contracts and SDK | Integrated tests pass | Contract suite 12/12 passed, including all six security-recheck edge cases. SDK remains a types and artifact-validation foundation without transport or model execution. |
| Native engine and CLI | Local verification passes | Native suite 54/54; CLI 4/4 in the integrated run. The pushed `1df9843` test-isolation fix passes the focused test and full native suite. The pretrained CPU artifact was verified and model-file SHA-256 remained unchanged. |
| MCP metrics/masking | Integrated tests and pretrained E2E pass | MCP suite 19/19. The pretrained GPT-2 E2E passed through MCP SDK, service, local bridge, Python engine, export, and CLI verification. |
| Browser workbench | Integrated tests/build pass | 35 browser/WebGPU tests passed across four files; WebGPU and web builds passed. Final dist is 323,443 bytes across 11 files. Physical GPU and selected-file picker/download remain unverified. |
| Security review | Reviewed regressions pass | Six contract edge cases and both browser races have passing tests. No high-severity issue was found in the completed review. MCP request-rate limiting remains future hardening before broad hosted use. |
| Performance/resource audit | Recorded single-run sample | One pretrained CPU run measured 3,823.766 ms engine time, 4,814.91 ms CLI wall time, and 973,611,008 bytes sampled process-tree working set; see [performance handoff](handoffs/alter-performance-final.md). This is not a benchmark or hard memory limit. |
| Static site release | Deployed and checked | `TaxCollector23/ranganbalaji` commit `ab2d75e2526d8c7df44f0416776c2d1690a29e9c` is live. Both Vercel deployments succeeded; landing, workbench, docs, `llms.txt`, and all seven assets returned HTTP 200. |
| Documentation sync | Local docs and Notion updated | Current test, source, deployment, and limitation records are reconciled. Root will commit/push the local documentation changes. |
| Root integration/source delivery | Source pushed; CI passed | Latest private source commit is `1df9843808284d2f58c963b0f915ce813f5982a8`; run `50222350473` passed both JavaScript and native jobs, including Ruff and 54 native tests. |

The final integrated local matrix before the test-isolation-only follow-up passed 70 JavaScript tests (contracts 12, CLI 4, browser/WebGPU 35, MCP 19), build and lint; `npm audit` reported 0 vulnerabilities across 262 dependencies. Native pytest passed 54. The source follow-up then passed focused and full native pytest; CI passed Ruff and both jobs. Actual browser file-picker/download interaction and physical browser GPU remain unverified because the user stopped Computer Use. Render deployment and npm publication remain deferred.
