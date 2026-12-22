# Engineering memo: model IR, metadata inspection, and memory estimates

Added versioned TypeScript and Python model-spec/report contracts, canonical
hook descriptors, and a model-derived memory estimator. The estimate reports
exact Safetensors weight bytes separately from KV cache, one-layer activation
workspace, requested hook capture storage, and the configured 20% overhead.
KV cache uses the configured KV-head count. It does not claim a device fit or
derive free GPU memory.

Added local and explicit HTTP-range metadata readers. They read bounded config,
index, and Safetensors header bytes and never fetch tensor payloads. Reports
scope hashes to config/index content and each Safetensors prefix plus header.
The required config and supported architecture information remain explicit;
unknown families are inspectable but reported as not yet supported. Metadata
inspection can describe files above the separate execution-size cap.

Added shared runtime limits v1: 16 MiB per header, 32 MiB aggregate headers,
1 MiB config JSON, 256 KiB JSON control request, and 120 seconds per
operation. Browser and native readers load the same checked-in JSON; the
engine wheel includes its package-data copy. Legacy browser/native shard and
tensor-count caps remain backend-specific. Browser Blob structured-clone
messages do not use the serialized JSON request cap.

Verification on the phase 1–3 worktree:

- `npm run build` — passed across all workspaces; no TypeScript or Vite
  warnings.
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src npm test` —
  97/97 JavaScript tests passed (contracts/research 24, CLI 4, WebGPU 48, web
  guide 2, MCP 19).
- `PATH=/tmp/alter-py-env/bin:$PATH PYTHONPATH=packages/engine/src python -m
  pytest -q tests/native` — 121/121 passed.
- Targeted Ruff and `npm run lint` — passed.
- `git diff --check` — passed.
- `pip wheel --no-deps --no-build-isolation --wheel-dir
  /tmp/alter-wheel-check packages/engine` — passed; inspected wheel includes
  `alter_engine/runtime-limits.v1.json`.

An earlier test invocation selected system Python 3.9, which lacks
`typing.Self`; rerunning with the existing Python 3.12 environment above
passed. No model weights, CUDA/MPS device, or real remote model endpoint were
used. The metadata tests use deterministic fixtures, so this does not establish
pretrained inference support or physical GPU behavior. Reader and estimator
results are metadata/resource estimates, not proof that a model will execute.

Next action: integrate the contract into the independently owned native
adapter/runner and Workbench protocol branches, then have the coordinator run
the full integrated verification matrix. Branch commit `278da0a` contains the
phase 1–3 implementation; this memo is a follow-up documentation commit.
