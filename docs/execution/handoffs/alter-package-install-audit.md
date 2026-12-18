# CLI package installation audit

Agent: `alter-package-install-audit`<br>
Role: Disposable Windows package install verification<br>
Requested model: GPT-6 Luna<br>
Effective model: Not observable<br>
Requested reasoning: xhigh<br>
Effective reasoning: Not observable

## Task

Verify the private CLI package by packing it and installing it locally in an isolated project on Windows. Do not publish or install globally.

## Commands and results

- From the repository root, `npm pack --workspace @aule-labs/alter --pack-destination <temp>` created a 3.8 kB tarball containing `package.json`, `bin/alter.js`, `README.md`, and `LICENSE`.
- From a separate temporary project, `npm install --no-save --ignore-scripts <tarball>` succeeded and reported 0 vulnerabilities.
- `node_modules\.bin\alter.cmd --help` exited 0 and listed the available commands.
- `node_modules\.bin\alter.cmd --version` exited 0 and printed `0.1.0`.
- With `PYTHONPATH` set to `packages/engine/src`, `alter model inspect <nonexistent-path> --json` exited 1 and returned `{ "error": { "code": "MODEL_INVALID", "message": "The model path does not exist." } }`.

This exercised the installed Windows npm command shim, Python selection, source-engine import, and structured error propagation. The package intentionally does not bundle or install PyTorch or other Python engine dependencies. `--help` and `--version` work without Python; native operations require the documented Python environment. `ALTER_PYTHON` can select an interpreter.

## Cleanup note

The temporary audit project is at `C:\Users\RANGAN~1\AppData\Local\Temp\alter-cli-install-audit-3f379518ee744ef4a421f266e6b7badb`. Recursive cleanup was attempted but the execution policy rejected the operation. The directory remains isolated under the user's temp directory and contains no repository files.

No repository source or package configuration was changed by this audit. npm publication remains deferred.
