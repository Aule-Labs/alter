# ADR 0005: Versioned framework and capability support matrix

- Status: accepted
- Date: 2026-12-26

## Context

Model-family recognition, checkpoint inspection, fixture parity, pretrained
execution, individual interventions, and exported-checkpoint compatibility
are separate claims. A single `supported` flag cannot describe those
boundaries across frameworks, formats, dtypes, backends, and resource limits.
Existing artifact schemas already have versioned contracts and must remain
compatible.

## Decision

- Add the independent `framework-support-matrix.v1` JSON contract in
  `packages/shared` and its TypeScript validation entry point in the SDK.
- Identify each matrix row by framework/runtime versions, model family and
  architecture, checkpoint format, dtypes, and backend.
- Store separate status, evidence references, and limitations for each named
  capability. Use `supported`, `partial`, `unsupported`, or `unverified`.
- Describe resource limits with an explicit enforcement status and GPU-memory
  accounting scope. A file-size limit or adapter per-resource limit cannot be
  labeled as total free device memory.
- Keep evidence identifiers path-free. The schema validates evidence records;
  it does not run tests, inspect model weights, or prove that the referenced
  evidence is valid. Capability status may advance only after the owning
  verification runs and its result is recorded in maintained documentation.
- Leave existing artifact schema versions unchanged.

## Consequences

The matrix can express partial support without implying that a framework
loader enables every intervention or workflow. Producers must keep the rows
aligned with actual command and browser behavior. The contract itself is not a
runtime capability detector and must not be treated as one.

## Verification

Contract schema/runtime parity, strict duplicate-key parsing, fixtures, and the
SDK build are recorded in the current engineering memo and
[execution status](../execution/STATUS.md).
