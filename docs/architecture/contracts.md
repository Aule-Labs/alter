# Shared contracts

`packages/shared/src/types.ts` and `packages/shared/src/model-spec.ts` define the versioned contracts. JSON Schema files in `packages/shared/schemas/` cover experiment artifacts, model metadata, and shared runtime limits. `packages/shared/src/validation.ts` validates runtime payloads, arithmetic consistency, and artifact measurements. `packages/sdk` re-exports the public contracts and provides artifact validation helpers.

The contract family includes model manifests, tensor descriptors, backend capabilities, resource budgets, model sessions, evaluation and intervention specifications, experiment progress/results/artifacts, activation-patch results, dataset-experiment results, engine errors, remote jobs, and session descriptors.

The model IR uses `ModelSpec` and `ModelReport` v1.0, plus a canonical hook manifest with ten family-independent locations. `embed` identifies the embedding stream at the input to the first transformer layer: positional information may be combined with token embeddings or encoded in attention. The browser reader and native reader report model dimensions from config metadata and tensor counts and storage bytes from validated Safetensors headers. Header digests cover the eight-byte prefix and JSON header only; they do not hash tensor payloads. Unknown model types remain inspectable and report `not-yet-supported`.

`packages/shared/src/runtime-limits.v1.json` is the common versioned source for the 16 MiB per-header cap, 32 MiB aggregate header cap, 1 MiB config JSON cap, 256 KiB JSON request cap, and 120-second operation cap. Its `modelMetadata` section preserves the backend-specific parser ceilings: browser 64 shards/100,000 tensors and native 128 shards/50,000 tensors. The browser and native metadata readers derive their parser caps from this contract. Both readers accept lower per-call limits. The request cap applies to JSON control requests, not browser worker messages that carry local `Blob` references. The older standalone native CLI experiment budget remains a separate 30-minute limit.

Artifacts carry a schema version and reproducibility metadata. Model weights and large activation captures are excluded from the default artifact. Consumers should reject unsupported schema versions and malformed or internally inconsistent measurements instead of guessing at a migration.

The current focused contract tests include round trips for `ModelSpec`, canonical hooks, and shared runtime limits, plus JSON Schema validation for `ModelSpec`, `ModelReport`, and runtime limits. Full current test totals belong in `docs/execution/STATUS.md` and the engineering memo for the commit that produced them.

Build shared contracts before packages that import their generated declarations. From the repository root, `npm run build` runs shared first, then SDK, WebGPU, web app, and MCP service. Contract fixtures and tests live in `tests/contracts/`.
