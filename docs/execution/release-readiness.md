# Release-readiness checks

Date: 2026-12-19

- `npm pack --dry-run -w @aule-labs/alter`: passed; package contains the CLI
  entrypoint, README, license, and package metadata.
- `npm pack -w @aule-labs/alter --pack-destination <temp>` followed by a local
  npm install from that tarball: passed. The installed package returned version
  `0.1.0` and CLI `--help` listed commands.
- Python wheel and source archive build from `packages/engine` using Python
  3.14/setuptools: passed. The final `alter_engine-0.1.0-py3-none-any.whl` is
  43,828 bytes; `alter_engine-0.1.0.tar.gz` is 41,717 bytes.
- The clean Python 3.14 venv installed the wheel with `--no-index --no-deps`.
  `alter-engine --help` passed. `doctor --json` returned its expected exit code
  `1` because the clean environment deliberately lacked PyTorch, Transformers,
  and Safetensors extras; no native inference claim is made for that venv.
- Wheel inspection confirmed all engine Python modules (including adapters and
  interpretability), the `alter-engine` entry point, `License-Expression: MIT`,
  and optional native/test requirements.
- The `build` frontend is not installed in the selected interpreter. Equivalent
  local wheel and sdist builds passed through pip/setuptools' installed backend.
- Packaging metadata now declares `setuptools>=77`, which supports the PEP 639
  SPDX license and `license-files` fields. The Python 3.11 interpreter had
  setuptools 65.5.0; a build-isolated run could not download build requirements
  because its certificate verification failed. The successful clean install
  used Python 3.14, within the declared `>=3.11` range.

No package was published. The generated artifacts remain outside the
repository under the operating-system temp directory.
