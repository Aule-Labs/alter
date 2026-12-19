# Experiment artifacts

Alter has separate native and browser result formats.

## Native CLI artifacts

Native `.alter` artifacts are versioned JSON documents containing model
identity and fingerprint, the evaluation, resource budget, intervention,
measured baseline and modified values, warnings, and limitations. They omit
model weights, credentials, and local model paths.

Verify a native experiment artifact with:

```sh
node packages/cli/bin/alter.js experiment verify result.alter.json
```

Activation-patch and dataset experiments also emit versioned JSON results;
their schemas and shared runtime validators are in `packages/shared`. A valid
artifact establishes structural and arithmetic consistency. It does not
reproduce a measurement without the same checkpoint, tokenizer, inputs,
intervention, device, precision, and software.

## Browser fixture and dense-model artifacts

The browser workbench exports its own `alter-browser-dense-experiment` JSON
format. The workbench validates that format when importing a result. The native
CLI verifier does not accept browser artifacts. Neither format contains model
weights.

See the [versioned schema directory](../packages/shared/schemas/),
[contract overview](architecture/contracts.md), and
[browser workbench guide](browser/workbench.md).
