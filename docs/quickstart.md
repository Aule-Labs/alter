# Five-minute quickstart

This quickstart uses Alter's explicitly labeled deterministic browser fixture.
It needs no checkpoint download. The fixture is not a pretrained model and its
measurements are not research results.

## Try the browser fixture

From the repository root, install dependencies and start the web workbench:

```sh
npm ci
npm run dev --workspace @alter/web
```

Open `http://localhost:5173/alter-ai/`. In **Optional test**, choose **Enable
browser testing**, then **Run sample fixture**. The workbench shows baseline
and modified values for a small deterministic dense network. Adjusting the
activation scale changes the explicitly labeled fixture run. Choose **Export
JSON** to save the result; import it from **Recent experiments** to check that
the browser accepts the artifact format.

The fixture path requires WebGPU when run. If the browser has no compatible
adapter, use static inspection or continue with the native CLI below. Running a
fixture never falls back silently to another model.

## Run a local GPT-2 experiment

The native engine never downloads model weights. Install its optional
dependencies in the Python environment the CLI will use:

```powershell
py -3 -m pip install -e "packages/engine[native]"
```

Check the engine and inspect a GPT-2 checkpoint already on disk:

```powershell
node packages/cli/bin/alter.js doctor --json
node packages/cli/bin/alter.js model inspect C:\path\to\local\gpt2 --json
```

Run one CPU attention-head ablation and verify the portable result:

```powershell
node packages/cli/bin/alter.js experiment run C:\path\to\local\gpt2 `
  --prompt "The capital of France is" --target-token " Paris" `
  --negative-token " London" --metric logit-difference `
  --intervention attention-head-ablation --layer 0 --head 0 `
  --device cpu --output attention-head.alter.json --json

node packages/cli/bin/alter.js experiment verify attention-head.alter.json
```

The target and negative text must each tokenize as one token. The command uses
the supplied local checkpoint, reports its actual measurements, and writes a
versioned artifact without embedding weights or local file paths. See
[CLI installation](cli/installation.md), [commands](cli/commands.md), and
[troubleshooting](troubleshooting.md).
