# CLI installation

The `@aule-labs/alter` npm workspace is private and unpublished. Use a source checkout with GitHub access; no global npm installation is currently available.

## Requirements

- Node.js 20 or later and npm.
- Python 3.11 or later for native engine operations.
- PyTorch, Transformers 4.x, and Safetensors for native experiments. Dependencies are kept out of the Node package so the CLI does not download PyTorch automatically.

## Install from source

From the repository root:

```sh
npm ci
```

Install the optional native backend in the interpreter the CLI will use:

```powershell
# Windows
py -3 -m pip install -e "packages/engine[native]"
```

```sh
# macOS/Linux
python3 -m pip install -e "packages/engine[native]"
```

Run the source executable:

```sh
node packages/cli/bin/alter.js --help
node packages/cli/bin/alter.js doctor --json
```

`doctor` exits with code 1 when native dependencies are missing and reports the installed Python, PyTorch, Transformers, and Safetensors versions. Native execution is CPU-only; device-wide GPU availability and free memory remain unknown and are not queried. Help and version work without native dependencies.

To select a specific interpreter, set `ALTER_PYTHON` to that executable. Install the engine dependencies into the same environment. On Windows the default CLI search uses `py -3` before `python`; on macOS/Linux it tries `python3` then `python`.

Safetensors inspection and statistics do not require the native extras:

```powershell
py -3 -m pip install -e packages/engine
```

## Development

```sh
npm ci
npm run build
npm test
```

```powershell
py -3 -m pip install -e "packages/engine[test]"
py -3 -m pytest tests/native -q
```

Package metadata and wheel contents are checked in CI. Alter does not publish packages or install pretrained model weights automatically.
