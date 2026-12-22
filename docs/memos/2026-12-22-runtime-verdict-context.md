# Engineering memo — context-aware runtime verdicts

Added an optional `estimateBytesAtContext` callback to runtime demand. Callers can now provide the complete memory total at each context length, including KV cache, context-dependent activations, hooks, and overhead. The existing `fixedBytes + kvBytesPerToken × context` path remains available for linear estimates. When the requested context does not fit, the verdict searches for the largest fitting smaller context using binary search; the callback contract requires a monotone estimate over positive context lengths.

Callback exceptions, non-safe-integer results, negative or missing estimates, and arithmetic overflow return `unknown_device`. WebGPU still receives no fit claim when total usable GPU memory is unavailable.

Added browser verdict tests for a quadratic attention-pattern hook estimate, callback overflow and exceptions, an invalid callback result during context search, the linear fallback, and unknown WebGPU memory.

Verification in `codex/runtime-web-ui`:

- `npx vitest run --root . tests/browser/runtime-verdict.test.ts` — **14 passed**.
- `npm run build` — passed for `@alter/shared`, `@alter/sdk`, `@alter/webgpu`, `@alter/web`, and `@alter/mcp`; no TypeScript or Vite warnings.
- `npm run lint` — passed with no warnings.
- `git diff --check` — passed.
- `limitcheck status --json` — unavailable in this shell because no provider usage snapshot was supplied; no quota percentage was inferred.

Limitations: the callback's monotonicity is an API contract required by the binary search; this helper does not exhaustively prove monotonicity. This change does not migrate call sites to provide a context-aware estimator. The existing Workbench caller remains browser-specific and must keep WebGPU fit unknown when total device memory is unknown.
