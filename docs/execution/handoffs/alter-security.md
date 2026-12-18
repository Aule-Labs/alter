# MCP security and load review

Agent: `alter-cli` (independent read-only MCP reviewer)<br>
Updated: 2026-12-18 01:32 UTC<br>
Scope: `services/mcp/src/` and `tests/mcp/`. No MCP implementation files were changed by this review.

## Review result

The reviewed MCP implementation enforces principal-scoped API access and session-scoped bridge tokens. API keys and bridge tokens are stored as SHA-256 digests and compared in constant time. MCP callers can only access sessions owned by their authenticated principal. Model paths and weights are not returned by MCP tools.

The bridge invokes the fixed Python engine module with an argument array and no shell. It removes Alter API-key variables from the Python child environment, rejects non-local plain HTTP service URLs, redacts local model paths from errors, caps captured output and result sizes, and bounds progress-line buffering. Cancellation and session/job expiry terminate the local child and wait for process close before removing its temporary work directory; termination escalates after the grace period.

Strict result validation now accepts the native engine's emitted shapes: nullable/overflow tensor statistics, signed component-scan deltas, optional activation-capture summaries, and artifact IDs of the form `<experiment UUID>.alter`. The bridge rebinds a CLI artifact's ID, model identifier, and embedded result to the queued MCP experiment before posting it; a protocol regression starts from a distinct native UUID and verifies the rebound ID/result through retrieval and export.

## Resource bounds and isolation

- 32 active sessions total, 8 per principal, and 4 models per session. Closing or expiring a session immediately removes its models, jobs, and results.
- 4 pending jobs per session, 1 running per session, and 4 running across the service; 128 retained jobs total.
- Request bodies are limited to 256 KiB. Model manifests, results, and exported artifacts are limited to 1 MiB.
- Defaults cap models at 10 GiB, declared CPU memory at 8 GiB, GPU memory at 0 bytes, context at 1,024 tokens, examples at 8, scan candidates at 32, forward passes at 96, operations at 120 seconds, and tensor-stat samples at 1,000,000 elements.
- Authentication is checked on MCP and bridge routes. `/health` is liveness; `/ready` requires configured authentication.

These are application-level bounds. The service does not enforce an operating-system memory limit on the local Python engine. Model-memory estimates are not a process sandbox. State is in memory, so a service restart or sleep loses sessions, queued jobs, and results. There is no cross-instance queue or state coordination; use one service instance.

The MCP service itself does not terminate TLS. The hosted deployment must provide HTTPS at its ingress. It binds `0.0.0.0` by default for hosting; local-only use should set `HOST=127.0.0.1`.

## Verification

Independently run after the MCP changes stabilized:

```powershell
npm --workspace services/mcp test
```

Result: passed. The command built the TypeScript service, then all **12/12** MCP tests passed. Coverage includes Streamable HTTP initialization and tool discovery, API-key and session isolation, immediate session cleanup, bounded tensor metadata and result retrieval, overflow/no-finite tensor stats, signed scan deltas, native artifact retrieval/export, queue and aggregate running-job bounds, bounded progress buffering, session-expiry cancellation, and child termination/wait behavior.

The protocol integration test uses a metadata fixture; it does not load a real model through the MCP bridge. Local numerical execution was separately verified by the native engine/CLI tests in `docs/execution/handoffs/alter-cli.md`. This review did not deploy the MCP service or run an external penetration or load test.

## Remaining operational limits

When the bridge receives a permanent 401/410 or `SESSION_EXPIRED`, it now exits its polling loop with a message that the operator must restart it to create a replacement session. The bridge does not automatically recreate sessions. Service restarts still discard in-memory sessions and results; active engine jobs remain bounded by their operation deadline and cancellation handling.

No external penetration test, multi-instance test, or production deployment was performed by this review.

The Render Blueprint remains preparation only, with automatic deploy disabled. No Render deployment or npm publication was performed.
