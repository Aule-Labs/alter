# ADR-0001: Record backend-specific model metadata caps

- Status: Accepted
- Date: 2026-12-22

## Context

The browser and native metadata readers have different established bounds:
the browser accepts at most 64 Safetensors shards and 100,000 tensors, while
the native parser accepts at most 128 shards and 50,000 tensors. The values
were enforced in backend source but were absent from the shared runtime
contract, so consumers could not inspect the limits from one versioned
contract.

## Decision

Record the existing limits in `runtime-limits.v1.json` under
`modelMetadata.browser` and `modelMetadata.native`, with `maxShards` and
`maxTensors` fields. Keep both backend values unchanged. Native parsing reads
its caps from the shared contract, and the browser metadata reader uses its
browser entry. A reader may choose a stricter per-operation bound but cannot
raise its backend ceiling.

The native `alter inspect <path>` command uses `inspect_model_metadata` to
report local config and Safetensors header information. It does not load
tensor payloads or download models. Existing `alter model inspect` retains
its execution-manifest behavior.

## Consequences

- Shared TypeScript and Python readers validate that both backend cap objects
  are present and contain positive integer values.
- The runtime-limits JSON schema rejects missing, extra, or nonpositive cap
  fields.
- Tier 0 remains available for unknown architectures and does not imply that
  inference is supported.
- The estimator marks config-inferred tied-embedding deduplication as an
  estimate because metadata cannot verify runtime parameter sharing.

## Verification

Exact build, test, lint, and Ruff outcomes for the implementation commit are
recorded in the engineering memo and execution log for that commit.
