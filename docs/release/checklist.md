# Local release-readiness checklist

This checklist is for a maintainer validating a source checkout. It does not
publish packages, deploy services, or download model weights.

## Required checks

From the repository root:

```sh
npm ci
npm run build
npm run lint
npm test
```

For the native engine, install the optional dependencies explicitly in the
interpreter that will run the CLI, then run:

```powershell
py -3 -m pip install -e "packages/engine[test]"
py -3 -m pytest tests/native -q
py -3 -m alter_engine.cli doctor --json
```

The CLI package can be inspected without publishing:

```sh
npm pack --dry-run -w @aule-labs/alter
```

## Evidence to record

- Git revision and working-tree status.
- Node, npm, Python, PyTorch, Transformers, and Safetensors versions.
- Exact build, lint, JavaScript, and native test commands.
- Browser build output and route check, when the web package changed.
- Adapter capability output from `alter doctor --json`.
- Any skipped hardware or architecture verification.

Do not report a package as published, an architecture as supported, or a GPU
path as verified unless the corresponding command ran successfully on the
reported environment. A clean source build is not a release or deployment.

## Rollback

Keep the prior verified Git revision available. If a release candidate fails
verification, stop publication/deployment, restore the previous revision in a
fresh checkout, and rerun the required checks. Do not delete model files or
artifacts as part of rollback; they may be needed to reproduce the failure.
