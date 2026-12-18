# MCP architecture

The MCP service exposes authenticated Streamable HTTP tools and keeps remote session state in memory. It stores model manifests and bounded job metadata, not model weight files. A local `alter bridge` process reads local models and polls a session-scoped bridge API for work. Experiment inputs and results cross the bridge; model weights stay on the machine running the bridge.

API keys identify principals. Session ownership is checked on each user and bridge operation, and bridge bearer tokens are stored as digests by the service. The service bounds active sessions, models, jobs, request and result payloads, model size, operation budgets, execution time, and per-session and aggregate concurrency. Closing or expiring a session clears its models, jobs, results, and drafts. Cancellation waits for the child engine to exit before its temporary workspace is removed.

The MCP interface accepts the native engine's target-token probability, logit-difference, cross-entropy, and single-target perplexity metrics. One intervention is allowed per run, including a reversible one-element weight mask on a supported named GPT-2 weight; the local engine restores the original parameter after measurement. Component scans continue to use bounded ablation candidates.

`/health` reports process liveness. `/ready` reports whether API-key authentication is configured. `/mcp` serves the MCP protocol. `/bridge/...` is a private polling API for the local bridge.

The service is not deployed. Its default state is process-local and is lost on restart or instance sleep. A bridge must be restarted to create a fresh session after the server invalidates that session. TLS is expected from the HTTPS deployment proxy. The bridge uses a local subprocess and is not an OS-level sandbox; run it with least privilege and only against trusted model files.

See [MCP setup](../mcp/setup.md), [available tools](../mcp/tools.md), and [Render preparation](../deployment/render.md).
