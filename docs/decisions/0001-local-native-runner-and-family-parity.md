# ADR 0001: Local native runner and family parity gates

- Status: accepted
- Date: 2026-12-21

## Context

Alter needs a small native interface that browser and local orchestration code
can invoke without moving model files off the machine. It also needs a common
hook vocabulary across model families without advertising unverified model
execution or interventions.

## Decision

- Use versioned JSON Lines over stdin/stdout for the native runner. Do not open
  an HTTP listener for model operations.
- Require local model paths, `local_files_only=True`, Safetensors weights, and
  `trust_remote_code=False`. Bound request size, model bytes, and accelerator
  memory before execution.
- Report actual placement and dtype, library versions, each checkpoint file's
  SHA-256 digest, and the manifest fingerprint with each successful runner
  response.
- Keep family adapter fixture parity separate from the experiment capability
  matrix. Hook/logit parity on a deterministic fixture does not enable
  pretrained-checkpoint or intervention claims.
- Treat MLX as unsupported until it has a separate model-loading and execution
  backend. The current native runner is based on PyTorch Transformers.

## Consequences

The runner is locally composable and has no network endpoint to secure, but
callers must manage a subprocess and line protocol. Model hashing reads the
complete bounded Safetensors files. New model families can report fixture
parity while the existing experiment capability gate remains conservative.
Hardware and pretrained support require separate evidence.

## Evidence

See [native runner and family adapter verification](../execution/native-family-adapter-verification.md)
and the [native engine architecture](../architecture/engine.md).
