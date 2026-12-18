# @alter/sdk

**Framework only.** The SDK currently exports Alter's shared TypeScript contracts and a validator/parser for completed experiment artifacts. It does not yet provide an HTTP client, local engine adapter, or remote session transport.

Install from a local checkout for now; the package is not published. Import `parseExperimentArtifact` to load JSON created by Alter and `validateExperimentArtifact` to inspect errors without throwing.

```ts
import { parseExperimentArtifact } from "@alter/sdk";

const artifact = parseExperimentArtifact(jsonText);
console.log(artifact.result.metrics);
```

Artifacts can include evaluation prompts and model metadata. Treat exported files as experiment data and share them only when appropriate. MCP connectivity is opt-in and transport credentials are not included in artifacts.

The canonical interfaces and JSON Schemas are in `@alter/shared`. Package builds run with `npm run build -w @alter/shared` followed by `npm run build -w @alter/sdk` in the monorepo. Do not publish this package until a supported client API is implemented and documented.

Experiment contracts support target-token probability, cross-entropy, token-level perplexity over supplied one-token targets, and positive-versus-negative logit difference. Weight masking is represented as a reversible `weight-masking` intervention on one named tensor index; the engine does not persist a changed model.
