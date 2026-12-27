# @alter/sdk

**Framework only.** The SDK exports Alter's shared TypeScript contracts, parsers and validators for completed experiment artifacts, and a parser/validator for path-free framework support matrices. It does not yet provide an HTTP client, local engine adapter, or remote session transport.

Install from a local checkout for now; the package is not published. Import `parseExperimentArtifact` to load JSON created by Alter and `validateExperimentArtifact` to inspect errors without throwing.

```ts
import { parseExperimentArtifact } from "@alter/sdk";

const artifact = parseExperimentArtifact(jsonText);
console.log(artifact.result.metrics);
```

Use `parseFrameworkSupportMatrix` and `validateFrameworkSupportMatrix` for the
separate, versioned framework/model capability record. It describes runtime and
framework versions, checkpoint formats, a capability-ID-keyed status map,
resource limits, and opaque evidence IDs. A passing matrix validator checks the record shape and
status/evidence rules; it does not run a model or independently verify the
evidence. When given raw JSON text, `parseFrameworkSupportMatrix` rejects
duplicate object property names before decoding. Object validation can only
check the already decoded value. The matrix does not embed checkpoint paths or
weights.

Artifacts can include evaluation prompts and model metadata. Treat exported files as experiment data and share them only when appropriate. MCP connectivity is opt-in and transport credentials are not included in artifacts.

The canonical interfaces and JSON Schemas are in `@alter/shared`. Package builds run with `npm run build -w @alter/shared` followed by `npm run build -w @alter/sdk` in the monorepo. Do not publish this package until a supported client API is implemented and documented.

Experiment contracts support target-token probability, cross-entropy, token-level perplexity over supplied one-token targets, and positive-versus-negative logit difference. Weight masking is represented as a reversible `weight-masking` intervention on one named tensor index; the engine does not persist a changed model.

Use `parseCheckpointExportRequest`, `parseCheckpointHistory`, and
`parseCheckpointExportResult` to validate the v1 native checkpoint export
contracts. They carry immutable checkpoint fingerprints, exact optimizer
interventions, evaluation and regression evidence, and raw input artifact
hashes. The SDK validates artifacts only; it does not execute the native
export or verify model behavior itself.
