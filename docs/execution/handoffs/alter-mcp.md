# MCP service handoff

Agent: `alter-mcp`<br>
Role: typed MCP service, local engine bridge, session/job security, and MCP tests<br>
Requested runtime: GPT-6 Luna Max; effective model and reasoning effort are not observable in this runtime.<br>
Updated: 2026-12-18 01:30 UTC<br>
State: implementation and MCP test suite verified locally. No commit, deployment, or package publication was performed.

## Implementation

- Added a typed MCP server using the official TypeScript SDK and Zod schemas. `POST /mcp` uses stateless Streamable HTTP with JSON responses. Tools cover capabilities, sessions, model metadata, tensor listing/statistics, experiments, scans, status, cancellation, comparison, and artifact export.
- Added bearer API-key authentication (`ALTER_MCP_API_KEY` or `ALTER_MCP_API_KEYS`) with SHA-256 digest storage and constant-time key comparison. API identities own isolated sessions. Each local bridge receives a random session-scoped token; the service stores only its digest. Model paths and weight data are not returned to MCP clients.
- Closed or idle-expired sessions immediately release model, job, draft, and result state. A 20-cycle create/close regression checks capacity under a one-session service cap.
- Added a local bridge that polls jobs and invokes fixed `alter_engine.cli` subprocess arguments on the computer holding the model. It removes API key variables from the Python child environment, caps captured output and temporary artifact size, redacts paths, bounds progress lines, enforces engine budgets, and waits for subprocess close before deleting job files.
- Bridge status polling treats HTTP 401/410 and `SESSION_EXPIRED` as a cancellation signal. Child shutdown sends a graceful termination, escalates to `SIGKILL` after the grace period, and waits for the close event.
- The idle bridge polling loop exits with a reconnect message on HTTP 401/410 or `SESSION_EXPIRED` rather than retrying an invalid session indefinitely.
- Added health and readiness endpoints. `/health` is liveness; `/ready` is unavailable until at least one valid API key is configured.
- Aligned strict result validation with native engine output: nullable/overflow tensor statistics, signed scan deltas, experiment capture summaries, and native artifact identifiers of the form `<experiment UUID>.alter`. Added result and export coverage for that exact artifact ID.

## Limits and behavior

- Defaults: 32 active sessions total, 8 per API-key identity, 4 models per session, 4 pending jobs per session, 1 running job per session, 4 running jobs across the service, and 128 retained jobs total.
- Requests are limited to 256 KiB. Manifests, results, and exported artifacts are limited to 1 MiB. Sessions expire after 15 minutes idle; terminal job results are retained for one hour; jobs expire after 30 minutes.
- Engine defaults: 10 GiB maximum model size, 8 GiB declared CPU budget, 0 GPU bytes, 1,024 context tokens, 8 evaluation examples, 32 scan candidates, 96 forward passes, 120 seconds per operation, and 1,000,000 sampled tensor elements.
- The MCP engine path currently supports the CPU backend and exactly one intervention for a run. Sessions and job state are in process memory and are lost on service restart or sleep. Closing a session or reaching idle expiration removes its models, jobs, and results immediately. When the bridge sees an invalidated session it exits with a reconnect message; start it again to create a new session. There is no persistent queue or cross-instance coordination; run one service instance for coherent state.
- Transport is stateless Streamable HTTP JSON mode at `/mcp`. The service does not implement SSE, WebSockets, OAuth, or persistent storage. Claude Code's documented bearer-header setup is supported. The Messages API MCP connector path is unverified because its documented `authorization_token` is an OAuth access token while Alter currently uses static API keys.
- The local bridge and service integration test uses a metadata fixture and verifies actual MCP SDK initialization, tool discovery, authentication, job delivery/completion, cancellation-related status, result retrieval, and artifact export. It does not load a model. Native execution was separately verified by the CLI/engine agent using a local synthetic GPT-2 checkpoint, not through this MCP integration test.
- The service estimates/checks engine memory budgets but does not impose OS-level process memory limits. Native Python model loading and forward calls may not stop immediately while inside an individual library call.
- `render.yaml` is deployment preparation only, uses `autoDeployTrigger: off`, and was not deployed. No automatic deployment workflow was created.

## Verification

- `npm --workspace services/mcp test` — passed, 12/12 tests. This command builds `services/mcp` before running `tests/mcp/*.test.mjs`.
- `npm run lint` — passed with no warnings.
- `npm --workspace services/mcp run build` — passed as part of the MCP test command.

## Local run commands

Install native engine dependencies in the Python interpreter used by the bridge:

```powershell
py -3 -m pip install -e "packages/engine[native]"
npm ci
npm --workspace services/mcp run build
```

Start the service with a randomly generated key (keep the same value in the local bridge terminal):

```powershell
$env:ALTER_MCP_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:PORT = "8787"
npm --workspace services/mcp start
```

In a second terminal, configure that same key and connect a local model:

```powershell
$env:ALTER_MCP_API_KEY = "<the same key>"
npm --workspace services/mcp run bridge -- --url http://127.0.0.1:8787 --model "D:\models\gpt2-small"
```

For a remotely hosted service, pass its HTTPS URL to the bridge. Non-local HTTP URLs are rejected to protect bearer tokens in transit.

## Files

- `services/mcp/` — MCP server, HTTP endpoints, auth, service state, bridge, package documentation, and Render preparation.
- `tests/mcp/` — service and official MCP SDK integration tests.
- `package-lock.json` — workspace dependency lockfile changes for the MCP SDK and Zod.
- `render.yaml` — root Render Blueprint preparation; not deployed and automatic deploy remains off.

## Next integration steps

- Run the full monorepo test/build suite and independent integrated security review.
- Keep Render undeployed and npm unpublished unless the user later authorizes those deferred actions.
- Update `docs/execution/agents.json` and `docs/execution/agent-status.md` from the orchestrator when recording final completion.
- Notion Alter page has the MCP handoff section; the orchestrator still needs to update overall integration status after its full monorepo audit.

## Focused integration checkpoint — 2026-12-18 03:32 UTC

Root reports `npm test -w @alter/mcp` passed 18/18 after the scan-output consistency fixes. The reported checks cover baseline metric equality, signed `absoluteChange`, `relativeChange`, candidate metric consistency, and the prior request/result binding regressions. The real pretrained GPT-2 MCP SDK → Streamable HTTP → local bridge → Python engine → export → CLI verification path also passed; see [test results](../TEST-RESULTS.md).

This is focused component evidence, not the full root suite. Web reliability review/tests and the full integration matrix remain open. The static redesign is not deployed, the Alter source is private and unpushed, CI is unverified, and Render remains undeployed.

At 03:47 UTC, the integrated root suite passed 19 MCP tests and the full `npm test`/build/lint/audit matrix passed; the pretrained GPT-2 MCP E2E also passed using the cached checkpoint. A later review found browser races unrelated to MCP completion; root is fixing them and will rerun verification before site deployment. The Alter source remains private and unpushed, CI is unverified, and Render remains undeployed.
