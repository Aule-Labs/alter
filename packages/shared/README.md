# @alter/shared

Authoritative TypeScript contracts and runtime validation for Alter's model manifests, model IR/reports, experiments, results, artifacts, errors, and MCP session bridge. JSON schemas under `schemas/` use the same `schemaVersion: "1.0"` contract revision. `src/runtime-limits.v1.json` is the common source for new parser/request/operation bounds; its exported TypeScript loader is `loadRuntimeLimits()`.

Use these contracts from browser, CLI, MCP, and SDK packages instead of defining parallel wire types. Runtime limits are enforced by the engine; the shared package validates the shape and arithmetic of requests and artifacts.

CPU-streaming checkpoint comparisons use `WeightDiffReport` and
`ConflictRadarReport`. Their JSON Schemas are
`schemas/weight-diff-report.v1.schema.json` and
`schemas/conflict-radar-report.v1.schema.json`; runtime validators are
`validateWeightDiffReport()` and `validateConflictRadarReport()`. The reports
contain header/config provenance and bounded-read accounting, but never raw
tensor values. Conflict labels are weight-geometry heuristics and do not
establish merge quality.

Model IDs and manifests must not contain local filesystem paths or credentials. Session descriptors expose only opaque IDs and expiration metadata; session tokens are transport credentials and must never be serialized into an artifact.

Native evaluation metrics are `target-token-probability`, `cross-entropy`, `perplexity`, and `logit-difference`. The existing `targetTokenId`/`targetText` is the target (positive) token; `logit-difference` also requires one global `negativeTokenId` or `negativeTokenText`. Cross-entropy and perplexity use the target-token negative log-likelihood; perplexity is the exponentiated mean over the supplied one-token target examples, not a long-form corpus score.

`weight-masking` temporarily replaces one flat-index value in a named supported weight tensor with `maskValue` (default `0`, constrained to `[-100, 100]`). The engine restores the in-memory weight after the modified evaluation and never writes the model file. The mask is serialized as intervention parameters for reproducibility.
