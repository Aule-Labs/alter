# Native runner and family adapter memo

## What changed and why

- Added `alter-engine-runner`, a versioned local JSON-lines interface over
  stdin/stdout. It rejects remote model URLs, retains local-only
  `trust_remote_code=False` Transformers loading, and reports model file
  digests, manifest fingerprint, package versions, requested/actual device,
  and parameter dtype.
- Added canonical hook bindings and local Safetensors loaders for GPT-2,
  Llama, Mistral, Qwen2, and GPT-NeoX/Pythia. Registry status distinguishes
  fixture parity from pretrained-checkpoint and intervention support.
- Added stored Transformers reference logits and selected values for every
  canonical hook, plus exact synthetic config/weight hashes, fixed token IDs,
  library versions, tolerance, and Qwen2 RoPE/GQA fixtures.
- Added MPS memory admission using the explicit `maxGpuBytes` budget and
  PyTorch's recommended MPS process memory minus current allocation. MLX
  returns an explicit unsupported-backend error because a separate MLX model
  backend is not present.
- Pinned the CI native reference stack in
  `packages/engine/requirements-verification.txt` so adapter comparisons use
  recorded dependency versions.
- Kept runtime metadata in the runner protocol envelope. Direct experiment
  artifact results remain unchanged and continue to validate against the
  existing versioned artifact contract.

## Verification

- `/tmp/alter-py-env/bin/python -m pytest -q tests/native` — **127 passed** on
  this host (the actual MPS fixture test skips where PyTorch MPS is unavailable).
- `/tmp/alter-py-env/bin/ruff check packages/engine/src/alter_engine/family_adapters.py packages/engine/src/alter_engine/runner.py packages/engine/src/alter_engine/experiments.py tests/native/test_family_adapters.py tests/native/test_runner.py tests/native/test_device_selection.py` — passed.
- `git diff --check` — passed.
- `/tmp/alter-py-env/bin/python -m pip install --no-deps --no-build-isolation -e packages/engine` — editable package install passed. The installed `alter-engine-runner` entrypoint returned the expected versioned JSON error for a nonexistent local model path.
- The native suite's `test_tiny_local_gpt2_executes_on_mps_when_available` ran
  an actual MPS path smoke test on a generated local tiny GPT-2 fixture. It
  completed on `mps:0` with float32 parameters. This is synthetic fixture
  evidence, not pretrained MPS verification.
- Re-ran one seeded local Safetensors fixture per family. All five families
  passed; max logit and hook error were `0.0`, top-5 agreement was `1.0`.
  Exact hashes and hook counts are in
  `docs/execution/native-family-adapter-verification.md`.

## Failures and limits

Initial tests found missing GPT-2 layer scoping and Tensor-versus-tuple
attention output differences in current Transformers. Both were fixed. Adding
runtime metadata directly to experiment results also broke the strict v1
artifact validator; the runner now opts into runtime metadata without
changing persisted artifact results.

Pretrained checkpoints, Llama/Mistral/Qwen2/GPT-NeoX experiments and
interventions, CUDA parity, and MLX remain unverified or unsupported. MPS
coverage is one local GPT-2 fixture on this host. The family fixture parity
check does not establish broad architecture compatibility beyond the tested
Transformers versions and tiny configurations.

## Next action

Integrate the shared Python `ModelSpec` contract into the adapter registry,
then rerun the native suite and verify the combined PR. Keep additional
families marked in progress until real local checkpoint and task-level
verification exists.
