# Contributing

Alter is an experimental engineering project. Contributions should state the supported input, behavior, tests, and known limits.

## Development

Use Node.js 20 or newer and Python 3.11 or newer. Run `npm install`, then `npm run build` and `npm test`. Install the native engine with `python -m pip install -e 'packages/engine[test]'`. Native model execution needs the optional PyTorch, Transformers, and Safetensors dependencies documented by the engine package.

Keep model execution local. Do not add automatic model downloads, external uploads, secrets, bundled checkpoints, or claims unsupported by tests. Update the relevant docs and execution records when interfaces change.

## Changes

Keep pull requests focused, use the shared types and schemas in `packages/shared`, and add regression coverage for parser, intervention, resource, and isolation behavior. Run the checks for every package affected by a change and include their exact outcomes.
