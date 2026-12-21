# Browser workbench

Open [`/alter-ai/workbench`](https://rangan.xyz/alter-ai/workbench) to inspect local model files. The workbench requests files through the browser's native picker. Selected files remain local to the page; the application does not upload them.

## Files and execution support

Safetensors files can be inspected for header metadata, tensor names, shapes, data types, byte ranges, and sampled statistics. To run a browser experiment, select Safetensors weights with a `config.json` that declares `model_type: "alter-dense-safetensors-v1"`, an evaluation vector and target index, and a supported dense layer map. Every mapped weight and bias must exist, be F32, have the configured shape, and be referenced exactly once. A model may have two to eight layers, with the final layer producing logits. The executable weights are capped at 32 MiB.

The browser runs the supported dense graph in a Web Worker through WebGPU. A baseline pass is compared with a hidden-layer activation-scaling intervention. The result includes probabilities, difference, execution timing, backend and limitations. If WebGPU is unavailable, the app reports that limitation; it does not claim native inference.

Files outside the execution subset remain available for static inspection where their Safetensors headers are valid. Unsupported layouts, data types, architectures, or configuration fields are rejected for execution with a specific error.

From the empty state, **Try bundled dense fixture** checks the current browser's WebGPU capability and runs the included deterministic two-layer fixture when supported. It does not download or load checkpoint files; its output is an execution example, not a pretrained-model result.

When tensor statistics are requested for multiple tensors in quick succession, the workbench only displays the newest request's result. Replacing the selected model invalidates any pending statistics request, so a late response from the previous selection is ignored.

## Export and privacy

An experiment artifact can be downloaded from the result view. The artifact contains model identity/fingerprint, evaluation configuration, intervention, measurements, elapsed time, and limitations. It does not embed the selected weight files. Nothing is sent to the static website host.

See [browser resource limits](resource-limits.md) and [the browser architecture](../architecture/browser.md).

## LLM-readable product guide

The public landing page links to [`/alter-ai/llms.txt`](https://rangan.xyz/alter-ai/llms.txt), a detailed text reference for the product, workbench UI, supported execution paths, privacy boundaries, resource caps, and research caveats. Its maintained source is `apps/web/llms-content.md`; `apps/web/scripts/generate-llms.mjs` regenerates the public asset before the web workspace starts in development or builds for production. Update the source guide when the implementation or support claims change. The build automates copying the maintained guide; it does not infer product behavior from code.
