# Alter release readiness audit

Checked 2026-12-18 02:17 UTC on Windows PowerShell. Scope: local package build/install checks, package metadata, repository visibility, and secret-scan evidence. No packages were published, and no product files were edited for this audit.

## Findings

- `gh api repos/Aule-Labs/alter --jq '{private,visibility,default_branch,size}'` returned `{"default_branch":"main","private":true,"size":0,"visibility":"private"}`. Visibility is private. The repository is still empty on GitHub, and the local `main` branch has no commits; all workspace files are untracked at this checkpoint.
- The npm CLI package `@aule-labs/alter@0.1.0` is marked private and packs only `LICENSE`, `README.md`, `bin/alter.js`, and `package.json`. `npm pack --dry-run --json --workspace @aule-labs/alter` passed: 3,791-byte tarball, 9,017 unpacked bytes, four entries.
- The isolated SDK installation passed. After building shared contracts and SDK, the packed `@alter/shared` and `@alter/sdk` tarballs installed into a temporary project. An ESM smoke test imported `parseExperimentArtifact` and `validateExperimentArtifact`, loaded `tests/contracts/fixtures/experiment-artifact.v1.json`, and confirmed both validation and deep-equal parsing.
- The isolated CLI tarball installation passed `alter --help` and `alter --version` (0.1.0), both exit 0. With `ALTER_PYTHON` and `PYTHONPATH` cleared, `py -3` had no importable `alter_engine` and `pip show alter-engine` found no global install. `alter model inspect <missing-path> --json` then exited 1 with the documented “Python engine package is not installed” message, confirming the tarball does not reach into the source checkout. With `ALTER_PYTHON` set explicitly to a separate venv containing the wheel below, the same CLI command reached the installed engine and returned structured `MODEL_INVALID`, exit 1. The CLI npm tarball is a thin frontend; it does not bundle the native engine or PyTorch, and its README documents source-checkout setup.
- After the Ruff cleanup, `py -3 -m pip wheel --no-deps --no-build-isolation --wheel-dir <temp> packages/engine` passed and produced `alter_engine-0.1.0-py3-none-any.whl` (26,985 bytes; SHA-256 `2503300de51f5c373708e8963e7f9a62346f678d4589d1d4a458e20fffc2473a`). Installed with `--no-deps` into a fresh temporary venv. The wheel contains the Python modules, console entry point, metadata, and MIT `LICENSE`.
- Installed-wheel checks passed for `alter-engine --help` and `--version`. `doctor --json` returned exit 1 and `nativeBackendAvailable:false` as expected because optional PyTorch/Transformers/Safetensors dependencies were deliberately not installed in the isolated venv. Inspecting a missing model returned structured `MODEL_INVALID`, exit 1.
- A focused repository scan for common OpenAI/GitHub/AWS credential prefixes and PEM private-key headers returned no matches. `gitleaks` and `trufflehog` are not installed. Git reports no tracked or staged files yet, so a tracked-diff scan cannot be claimed. The root agent separately reported a broader direct scan whose only match was the intentional `incorrect-bridge-token` negative test fixture.

## Ruff CI check

CI installs `ruff>=0.14.7` and runs `python -m ruff check packages/engine tests/native`. The first temporary-venv run on Ruff 0.17.8 found 18 violations; the full list was sent to the integration worker for review. After that worker's cleanup, rerunning the same command in the same Ruff 0.17.8 venv returned `All checks passed!` (exit 0). The integration worker also reported `py -3 -m pytest -q tests/native` passed 35/35.

```text
Ruff venv: `%TEMP%\alter-release-audit-ed459d0d2f6d43cb830d3df04163d261\ruff-venv` (Python 3.14; Ruff 0.17.8). All npm tarballs, wheelhouse, and temporary install environments are under the same `%TEMP%\alter-release-audit-ed459d0d2f6d43cb830d3df04163d261` directory, outside the repository.

## Release disposition

- The CLI, SDK, engine wheel build/install, and Ruff checks passed locally after the lint fix. The integration worker reports the native pytest suite passed 35/35.
- npm publication is deferred; the packages are private and the SDK is framework-only. PyPI publication is also deferred.
- GitHub visibility is verified private. The repository has no pushed commit yet, so the product source is not present on GitHub at this checkpoint.
- This audit did not deploy Render or alter production site deployment.
