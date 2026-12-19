# Alter engine

The `alter-engine` Python package provides local Safetensors inspection,
bounded tensor statistics, and controlled experiments for explicitly
supported model architectures. Model files remain on the machine running the
engine. The package does not download model weights or execute model-supplied
code.

## Install

The Python distribution is not published. From the Alter source repository,
inspection-only commands do not require PyTorch or Transformers:

```sh
python -m pip install -e packages/engine
```

Native GPT-2-compatible inference requires the optional dependencies:

```sh
python -m pip install -e "packages/engine[native]"
```

The `alter-engine` console command provides the Python CLI; the
`@aule-labs/alter` Node CLI is available from the repository checkout.

Run `alter-engine --help` to list commands and `alter-engine doctor --json` to
check the local runtime. GPT-2-compatible models are currently supported for
native inference. Other architectures may be inspectable while remaining
unsupported for execution. See the repository's model compatibility and CLI
documentation for the evidence-backed capability matrix.
