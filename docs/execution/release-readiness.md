# Release-readiness checks

Date: 2026-12-18

- `npm pack --dry-run -w @aule-labs/alter`: passed; package contains the CLI
  entrypoint, README, license, and package metadata.
- `py -3 -m build --wheel --sdist --outdir <temp> packages/engine`: unavailable
  because the selected Python environment does not have the `build` module.
- Equivalent local wheel build:
  `py -3 -m pip wheel --no-deps --no-build-isolation packages/engine --wheel-dir <temp>`:
  passed and produced `alter_engine-0.1.0-py3-none-any.whl` (40,525 bytes).

No package was published. The generated artifacts remain outside the
repository under the operating-system temp directory.
