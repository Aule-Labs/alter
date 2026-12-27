# Alter MCP service

The MCP service provides a stateless Streamable HTTP endpoint at `/mcp`. A lightweight Node process validates requests and holds bounded session/job state in memory. It never loads a model or imports PyTorch. A separately started local bridge polls for jobs and runs fixed `alter_engine.cli` commands against model paths selected on that computer.

## Local setup

Requirements: Node.js 20 or newer, Python 3.11 or newer, and a supported local model. For experiment execution, install the native engine dependencies:

```powershell
py -3 -m pip install -e "packages/engine[native]"
npm ci
npm run build --workspace @alter/shared
npm run build --workspace @alter/mcp
```

Generate an API key of at least 32 characters and set it in the server and local bridge environments. Keep the key out of command arguments and source control.

```powershell
$env:ALTER_MCP_API_KEY = py -3 -c "import secrets; print(secrets.token_urlsafe(32))"
$env:PORT = "8787"
npm --workspace @alter/mcp start
```

In a second terminal, set the same key and start the bridge with one or more local model paths:

```powershell
$env:ALTER_MCP_API_KEY = "<the same key>"
npm --workspace @alter/mcp run bridge -- --url http://127.0.0.1:8787 --model "D:\models\gpt2-small"
```

The bridge inspects each local model, assigns an opaque model identifier, and registers only bounded metadata with the server. The model path stays in the bridge process and is passed only as an argument to the local Python engine. The API key is removed from the Python child process environment. The bridge prints the session identifier; use `alter_list_sessions` and `alter_get_session` to find it in Claude.

The bridge defaults to `py -3` on Windows and `python3` elsewhere. Set `ALTER_PYTHON`, or use `--python` and repeat `--python-arg`, to select another interpreter. Set `ALTER_ENGINE_PYTHONPATH` or pass `--engine-source` if the engine source is outside this checkout.

## Claude Code

After the service is deployed to HTTPS, connect Claude Code using its remote HTTP transport. Claude Code's current MCP documentation recommends HTTP and shows bearer-header configuration:

```powershell
claude mcp add --transport http alter https://<your-service-host>/mcp --header "Authorization: Bearer $env:ALTER_MCP_API_KEY"
```

Then start the local bridge using that same account key and ask Claude:

> Inspect the model connected to Alter. Show its architecture, then run a bounded attention-head scan on these evaluation examples: ...

The bridge is not deployed with the MCP service. It must run on the machine that can read the model. MCP tool calls return queued job identifiers; Claude can poll status, retrieve results, cancel work, compare completed runs, and export the validated experiment artifact.

The Claude Messages API MCP connector also supports remote HTTP MCP servers and an `authorization_token` field, but Anthropic describes that field as an OAuth access token. Alter currently uses static bearer API keys and does not implement OAuth. The API connector path has not been verified for Alter. Claude Code's documented `--header "Authorization: Bearer ..."` configuration is the intended client setup.

## Authentication and session flow

Set one of these server variables:

- `ALTER_MCP_API_KEY`: a single account key, assigned principal `default`.
- `ALTER_MCP_API_KEYS`: a JSON array of objects, for example `[{"id":"alice","key":"<32+ characters>"}]`. Each ID owns a separate set of sessions.

The server hashes API keys and session bearer tokens with SHA-256 at startup/session creation and compares API keys in constant time. To revoke an API key, remove it from the environment and restart the service. The local bridge uses the API key only to create its session, then keeps the expiring session token in memory. Claude tools cannot read the bridge token.

The local bridge creates sessions through `POST /bridge/sessions`, registers model metadata, then polls `POST /bridge/sessions/{sessionId}/jobs/next`. It posts bounded results and progress updates to session-scoped endpoints. Session credentials grant only bridge operations for that session. MCP calls are scoped to the principal associated with their API key.

## Tools

- `alter_get_capabilities`, `alter_list_sessions`, `alter_get_session`
- `alter_get_model_info`, `alter_list_tensors`, `alter_get_tensor_stats`
- `alter_create_experiment`, `alter_run_experiment`, `alter_scan_components`
- `alter_optimize_model` queues the CPU optimizer only when the connected model manifest explicitly advertises `autonomous-optimization`.
- `alter_export_optimized_checkpoint` exports only an accepted optimization from the same live session after checking the registered source checkpoint hash. It accepts a safe destination basename, writes through the authenticated local bridge under `~/.alter/exports/<session-id>/` (or the local-only `ALTER_MCP_EXPORT_ROOT` setting), and returns a typed export receipt with history and a native logit-parity check. Filesystem paths never cross the MCP tool contract.
- `alter_get_experiment_status`, `alter_get_experiment_result`, `alter_cancel_experiment`
- `alter_compare_experiments`, `alter_export_experiment`

Experiments use the CPU backend and exactly one intervention. Evaluation metrics are target-token probability, positive-minus-negative logit difference, cross-entropy, and perplexity over the supplied single-token targets. Supported interventions are MLP channel ablation, attention-head ablation, layer contribution ablation, activation scaling, and reversible masking of one selected element in a supported named GPT-2 weight tensor. The mask is restored after the modified forward pass; model files are not changed or exported. Native execution supports GPT-2-compatible causal language models with Safetensors weights. Component scans remain bounded ablation-based importance measurements over supplied examples; they do not prove general capability or circuit function. Tensor statistics are computed by the local engine. No tool returns raw weights.

Autonomous optimization is a separate GPT-2-only operation. It accepts target-token probability, logit difference, or cross-entropy objectives and searches at most eight candidates for at most eight iterations on development examples. The selected stack is evaluated once against a caller-supplied held-out set and requested regression sets. Inference remains CPU-only with `maxGpuBytes` fixed to zero. The operation returns accepted, rejected, or no-candidate evidence plus a runtime intervention configuration; it does not rewrite or export checkpoint weights. Dataset IDs, split labels, and source are caller-attested. The native engine checks each evaluation's SHA-256 against its canonical request bytes, but that digest does not establish that the caller's held-out data is independent.

Checkpoint export requires a completed, accepted optimizer result with retained interventions. The server resolves that result and its original request inside the caller's session, verifies the model ID and source SHA-256 against the registered manifest, then gives the local bridge the exact request and result JSON plus a safe basename. The bridge rejects an existing destination and confines the export beneath its local export root. The native exporter writes a new checkpoint and history sidecar, reloads the output, and reports execution parity; MCP validates the receipt, history chain, source identity, and request/result hashes before returning it. The local sidecar retains the engine's model identifier, while the MCP receipt uses the session's opaque model identifier. Rejected or candidate-free results cannot be exported. MCP sessions and their optimizer evidence are in memory, so this path is unavailable after service restart or session expiry.

## Limits and behavior

The defaults are deliberately bounded:

- 32 active sessions total, 8 per API-key identity, and 4 registered models per session.
- 4 pending jobs and 1 running job per session; 4 running jobs across the service; 128 retained jobs total.
- 256 KiB request bodies, 1 MiB result bodies, and 1 MiB model manifests/artifacts.
- 15-minute session inactivity expiration; completed results are removed after one hour.
- 10 GiB maximum model bytes, 8 GiB declared CPU memory budget, 0 GPU bytes, 8 evaluation examples, 32 scan candidates, 96 forward passes, and a 120-second operation deadline.
- Optimizer requests are additionally capped at 8 candidates, 8 iterations, and 10,000 statistical resamples. The same combined 8-example, 96-forward-pass, and 120-second service limits apply; candidate workloads that exceed the declared forward-pass budget are rejected before queuing.
- Tensor-statistics requests sample at most 1,000,000 elements.

The bridge passes model, memory, context, example, forward-pass, and deadline limits to the engine CLI. Each bridge runs one engine job at a time, and the service caps running jobs across all sessions. Cancellation and deadlines terminate the child process and wait for its close event before removing temporary files. The service does not impose an operating-system memory limit, so engine memory checks are estimates rather than a hard process memory sandbox.

Sessions, queued jobs, and results are in memory and are lost when the MCP service restarts or sleeps. Closing a session or reaching its idle expiration immediately removes its models, jobs, and results. A stopped bridge closes its session; a crashed bridge leaves the session idle until expiration. If a service restart removes a bridge session, the bridge exits with a reconnect message instead of retrying forever; start it again to create a new session. The transport is stateless Streamable HTTP in JSON-response mode: `/mcp` accepts POST requests; legacy `/sse`, WebSocket transport, OAuth, persistent storage, and GPU execution through MCP are not implemented. `/health` reports liveness, and `/ready` returns success only when authentication is configured.

## Render preparation

The repository's root `render.yaml` defines one free Node web service, sets `autoDeployTrigger: off`, and uses `/ready`. It does not deploy the service or create an automatic deployment workflow. Configure `ALTER_MCP_API_KEY` (or `ALTER_MCP_API_KEYS`) in Render before a manual deploy. Free instances can sleep and restart; this in-memory service will lose sessions and jobs when that happens.

## Verification

```powershell
npm --workspace services/mcp run build
npm --workspace services/mcp test
```

The automated integration test uses the official TypeScript MCP client over Streamable HTTP with a metadata fixture; it verifies initialization, tool discovery, typed schemas, authentication, ownership, bridge delivery, and result retrieval. A separate manual release check used the official client through the local HTTP service and bridge to run a CPU experiment on a tiny synthetic GPT-2-compatible model, retrieve the result, and export an artifact with matching identity. A pinned pretrained GPT-2 CPU smoke run was separately verified through the CLI, not through MCP. See docs/execution/TEST-RESULTS.md.

The opt-in real bridge test is `ALTER_MCP_RUN_ENGINE_E2E=1 npm --workspace @alter/mcp test`. It initializes a tiny GPT-2 and tokenizer locally with installed Transformers, then exercises MCP HTTP, the local bridge, and the native CLI for a single intervention and an optimizer request. If the optimizer returns an accepted result, it also exercises the checkpoint export through MCP and checks the local output. Otherwise it verifies MCP refuses export. It downloads no model. The fixture verifies integration and identity handling only; it is not pretrained-model evidence or evidence of a statistically supported improvement.

To run the same MCP path with a caller-provided local GPT-2 checkpoint and an OptimizationRequest v1 file, set `ALTER_MCP_RUN_PUBLIC_GPT2_E2E=1`, `ALTER_MCP_E2E_MODEL_PATH`, and `ALTER_MCP_E2E_REQUEST_PATH` before running `npm --workspace @alter/mcp test`. The request is parsed locally, its model and optimization IDs are rebound to the authenticated MCP session, and MCP queues both optimization and checkpoint export. The test fixes the server ceiling at 108 examples and 256 forward passes with GPU memory set to zero; it fails unless the result is accepted with statistical support and the exported checkpoint reloads with logit parity. It writes the checkpoint under a temporary test directory and removes that directory on completion. It does not download weights or data. A successful run is evidence for that exact model and request; it is not a general guarantee of improvement.

## Reference documentation

- [MCP TypeScript SDK: Streamable HTTP](https://ts.sdk.modelcontextprotocol.io/server)
- [Claude Code: connect to MCP servers](https://code.claude.com/docs/en/mcp)
- [Claude Platform: MCP connector](https://docs.anthropic.com/en/docs/agents-and-tools/mcp-connector)
- [Render Blueprints](https://render.com/docs/blueprint-spec)
- [Render health checks](https://render.com/docs/health-checks)
