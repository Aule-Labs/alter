# SDK overview

`@alter/sdk` is a small, source-only TypeScript foundation. It re-exports the versioned shared interfaces and validates/parses completed experiment artifacts through the same runtime validator used elsewhere in Alter.

```ts
import { parseExperimentArtifact, validateExperimentArtifact } from "@alter/sdk";

const parsed = parseExperimentArtifact(jsonText);
const check = validateExperimentArtifact(unknownValue);
if (!check.valid) console.error(check.errors);
```

The package does not implement an HTTP client, local engine adapter, MCP transport, or model execution. `AlterBackend` is an interface for future implementations, not a working backend.

The final integrated `npm test` run passed all 12 contract tests, including artifact ID, metric aggregate, modified-example alignment, and six additional validation edge cases. The full JavaScript suite passed 70 tests, and both browser races found during the final audit have regression coverage. The SDK remains a validator and type foundation; it has no transport client or model execution.

The package is private and unpublished. From the repository root, build shared before the SDK:

```sh
npm run build -w @alter/shared
npm run build -w @alter/sdk
```

Schema sources and compatibility rules are in [`@alter/shared`](../architecture/contracts.md). The current SDK status is framework-only; publish it only after a supported client API exists and is documented.
