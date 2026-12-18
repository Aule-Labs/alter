# Shared contracts

`packages/shared/src/types.ts` is the authoritative TypeScript source for versioned interfaces. JSON Schema files in `packages/shared/schemas/` define the interoperable experiment specification and artifact documents. `packages/shared/src/validation.ts` validates runtime payloads, arithmetic consistency, and artifact measurements. `packages/sdk` re-exports the public contracts and provides artifact validation helpers.

The contract family includes model manifests, tensor descriptors, backend capabilities, resource budgets, model sessions, evaluation and intervention specifications, experiment progress/results/artifacts, engine errors, remote jobs, and session descriptors.

Artifacts carry a schema version and reproducibility metadata. Model weights and large activation captures are excluded from the default artifact. Consumers should reject unsupported schema versions and malformed or internally inconsistent measurements instead of guessing at a migration.

The final integrated `npm test` run passed all 12 contract tests, including artifact ID, metric aggregate, modified-example alignment, and six security-recheck edge cases (candidate intervention shape/required metrics, tensor-name length, cross-entropy subnormal parity, strict dates, root extras, and deeper nested extras/model-ID binding). The complete JavaScript suite passed 70 tests; the later browser-race fixes are covered in the 35 browser/WebGPU tests.

Build shared contracts before packages that import their generated declarations. From the repository root, `npm run build` runs shared first, then SDK, WebGPU, web app, and MCP service. Contract fixtures and tests live in `tests/contracts/`.
