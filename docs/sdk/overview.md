# SDK overview

`@alter/sdk` is a small, source-only TypeScript foundation. It re-exports versioned shared types for optimization requests/results and checkpoint export/history, and validates/parses completed artifacts through the same runtime validators used elsewhere in Alter.

```ts
import { parseExperimentArtifact, validateExperimentArtifact } from "@alter/sdk";

const parsed = parseExperimentArtifact(jsonText);
const check = validateExperimentArtifact(unknownValue);
if (!check.valid) console.error(check.errors);
```

The package does not implement an HTTP client, local engine adapter, MCP transport, or model execution. `AlterBackend` is an interface for future implementations, not a working backend.

The current integrated `npm test` run passed 203 JavaScript tests with 2 optional MCP E2Es skipped; the direct shared/SDK contract suite passed 39 tests. The native Python suite passed 340 tests. The SDK remains a validator and type foundation; it has no transport client or model execution.

The package is private and unpublished. From the repository root, build shared before the SDK:

```sh
npm run build -w @alter/shared
npm run build -w @alter/sdk
```

Schema sources and compatibility rules are in [`@alter/shared`](../architecture/contracts.md). The current SDK status is framework-only; publish it only after a supported client API exists and is documented.
