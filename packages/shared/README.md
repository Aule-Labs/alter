# @alter/shared

Authoritative TypeScript contracts and runtime validation for Alter's model manifests, model IR/reports, experiments, results, artifacts, errors, and MCP session bridge. JSON schemas under `schemas/` use the same `schemaVersion: "1.0"` contract revision. `src/runtime-limits.v1.json` is the common source for new parser/request/operation bounds; its exported TypeScript loader is `loadRuntimeLimits()`.

Use these contracts from browser, CLI, MCP, and SDK packages instead of defining parallel wire types. Runtime limits are enforced by the engine; the shared package validates the shape and arithmetic of requests and artifacts.

## Framework support matrix

`FrameworkSupportMatrix` is a separate versioned record in
`schemas/framework-support-matrix.v1.schema.json`. Each entry identifies a
framework/runtime version, model family and checkpoint format, backend, dtype,
per-capability status, resource limits, and verification evidence. Capabilities
are stored as an object keyed by capability ID, which makes duplicate IDs
unrepresentable. Complete duplicate entries are rejected; entries that share a
framework/model combination may differ in their recorded limits or limitations.
The SDK's raw JSON parser also rejects repeated object property names before
decoding. A matrix
entry describes support only when its evidence says what was checked; a model
config recognized by `ModelSpec` does not by itself mean inference or
interventions are supported. `supported` and `partial` capability statuses
require a passing evidence record, and `partial` also requires a limitation.
Evidence references are opaque path-free IDs. The matrix stores no model files,
weights, credentials, or local paths. Resource limits distinguish enforced,
estimated, and unknown bounds, and `gpuMemoryScope` distinguishes no GPU use,
application-accounted bytes, device-wide bytes, and unknown device-wide memory.

CPU-streaming checkpoint comparisons use `WeightDiffReport` and
`ConflictRadarReport`. Their JSON Schemas are
`schemas/weight-diff-report.v1.schema.json` and
`schemas/conflict-radar-report.v1.schema.json`; runtime validators are
`validateWeightDiffReport()` and `validateConflictRadarReport()`. The reports
contain header/config provenance and bounded-read accounting, but never raw
tensor values. Conflict labels are weight-geometry heuristics and do not
establish merge quality.

Model IDs and manifests must not contain local filesystem paths or credentials. Session descriptors expose only opaque IDs and expiration metadata; session tokens are transport credentials and must never be serialized into an artifact.

## Native checkpoint export history

`CheckpointExportRequestV1`, `CheckpointHistoryV1`, and
`CheckpointExportResultV1` define the v1 checkpoint export boundary. The
history records each exact GPT-2 optimizer intervention, objective and
regression measurements, decision, parent/output fingerprints, raw-input
request/result hashes, and replay-from-source reversal reference. Rejected
entries leave the checkpoint fingerprint unchanged; accepted entries advance
it. The export result is valid only after reload execution was checked within
its declared absolute logit tolerance. Its public fields contain checkpoint
fingerprints and normalized checkpoint file names, not filesystem paths.

Use `validateCheckpointExportRequestV1()`, `validateCheckpointHistoryV1()`,
and `validateCheckpointExportResultV1()` with the schemas
`checkpoint-export-request.v1.schema.json`,
`checkpoint-history.v1.schema.json`, and
`checkpoint-export-result.v1.schema.json`. Cross-field fingerprint and
decision rules are enforced by the runtime validators; JSON Schema covers the
portable object shapes.

Native evaluation metrics are `target-token-probability`, `cross-entropy`, `perplexity`, and `logit-difference`. The existing `targetTokenId`/`targetText` is the target (positive) token; `logit-difference` also requires one global `negativeTokenId` or `negativeTokenText`. Cross-entropy and perplexity use the target-token negative log-likelihood; perplexity is the exponentiated mean over the supplied one-token target examples, not a long-form corpus score.

`weight-masking` temporarily replaces one flat-index value in a named supported weight tensor with `maskValue` (default `0`, constrained to `[-100, 100]`). The engine restores the in-memory weight after the modified evaluation and never writes the model file. The mask is serialized as intervention parameters for reproducibility.
