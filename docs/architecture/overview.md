# Architecture overview

Alter is a local model-analysis project with a static browser interface, native Python engine, JavaScript CLI, MCP orchestration service, and shared JSON contracts. The web host serves static files. Model files and expensive model execution remain on the user’s computer.

```text
Local model files ──> browser worker / browser backend
        │
        └───────────> native Python engine <── CLI
                                ▲
                                │ bounded local engine bridge
                            MCP service

Shared versioned schemas connect the browser, engine, MCP service, artifacts, and SDK.
```

`packages/shared` defines model manifests, tensor descriptors, backend capabilities, resource budgets, sessions, experiment specifications and results, artifact formats, engine errors, and remote job/session types. `packages/sdk` validates portable JSON artifacts. The SDK is intentionally a foundation.

The native engine owns supported architecture loading, inspection, interventions, metric evaluation, resource accounting, cancellation, and reproducible artifact generation. The CLI exposes those operations for local automation. The browser packages own safe local file inspection and the browser execution path. The MCP service provides typed orchestration tools and constrained jobs without uploading local weights.

Support claims must track tested behavior. The initial model family, file requirements, and operations appear in engine and workbench output after those components pass verification. See [testing evidence](../testing/verification.md) and [research limits](../research/limitations.md).
