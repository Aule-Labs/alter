# Browser workbench

Open [`/alter-ai/workbench`](https://rangan.xyz/alter-ai/workbench) to inspect local model files. The workbench requests files through the browser's native picker. Selected files remain local to the page; the application does not upload them.

## Choose the path for your question

| If you want to know... | Use... | Boundary |
| --- | --- | --- |
| Which tensors, shapes, and data types a local file contains | Browser Workbench | It can show bounded statistics, but tensor statistics alone do not explain model behavior. |
| How a local GPT-2 prompt's next-token scores change | Workbench GPT-2 CPU path | Uses the local checkpoint and tokenizer, runs a baseline and one residual-scale intervention, and caps prompts at 128 tokens. |
| How a browser WebGPU intervention works | The bundled Dense fixture or a matching `alter-dense-safetensors-v1` graph | WebGPU is required. This is a small Dense graph, not a pretrained Transformer. |
| How to search several GPT-2 interventions and export an accepted checkpoint | Native CLI; MCP can queue the same engine through its local bridge | The browser does not run this multi-iteration optimizer or export a GPT-2 checkpoint. |
| Whether Alter can run a hosted API model | It cannot | Alter does not send inference requests to hosted model APIs. Remote metadata inspection reads configuration, index, and Safetensors headers only. |

For file structure, choose model files in the Workbench. For a single GPT-2 prompt comparison, select its local config, tokenizer files, and Safetensors checkpoint and use the CPU run. For multi-iteration GPT-2 optimization and checkpoint export, use the native CLI. For browser optimization, import a supported Dense v1 Safetensors file and provide development, held-out, and regression examples; the Workbench searches the supported activation-scaling changes and only retains a candidate that passes its held-out gate.

## Files and execution support

Safetensors files can be inspected for header metadata, tensor names, shapes, data types, byte ranges, and sampled statistics. To run a browser experiment, select Safetensors weights with a `config.json` that declares `model_type: "alter-dense-safetensors-v1"`, an evaluation vector and target index, and a supported dense layer map. Every mapped weight and bias must exist, be F32, have the configured shape, and be referenced exactly once. A model may have two to eight layers, with the final layer producing logits. The executable weights are capped at 32 MiB.

The browser runs the supported dense graph in a Web Worker through WebGPU. A baseline pass is compared with a hidden-layer activation-scaling intervention. The result includes probabilities, difference, execution timing, backend and limitations. If WebGPU is unavailable, the app reports that limitation; it does not claim native inference.

## Dense v1 optimization

The Workbench can run a bounded Dense v1 optimization against user-supplied numerical examples. One development example ranks two mapped activation-scaling candidates; at least five held-out objective examples and one held-out regression set are required. All splits together are capped at eight examples and the operation at 16 forward passes. It uses a one-sided paired sign-flip test and bootstrap bound and rejects candidates that miss the requested minimum effect, statistical gate, or regression limit. An accepted result can be downloaded as an optimized Dense v1 Safetensors checkpoint and reloaded by the Dense v1 loader. A rejected result does not create an optimized export. This is an early, narrow search with a small development sample. The tests cover Dense graphs and supplied numeric rows; they do not establish a pretrained Transformer improvement or dataset independence.

Files at or below the 3,000,000,000-byte browser execution selection cap remain available for the existing Safetensors tensor list and on-demand statistics, even when their architecture is not executable. Files above that cap can still receive a Tier 0 metadata report when the user selects a valid `config.json` and Safetensors shards; multiple shards also require `model.safetensors.index.json`. That report reads the config and bounded Safetensors headers only. It does not read tensor payloads, show individual tensors, sample values, or enable execution. The 3 GB cap applies to the execution inspection path and is not a global metadata admission gate. Header-only metadata still observes the separate 64-shard, 16 MiB per-header, 32 MiB combined-header, 100,000-tensor, and 1 MiB JSON limits.

## GPT-2 CPU comparison

The Workbench's GPT-2 browser path uses CPU typed-array execution and does not
request a GPU. It streams the local Safetensors file, uses the local GPT-2 BPE
tokenizer, and compares a baseline next-token distribution with one
user-selected residual-scale change at one layer. One comparison uses two
forward passes and accepts up to 128 prompt tokens. It does not generate text,
search candidate edits, produce an optimization result, or export a Transformer
checkpoint. The native optimizer and exporter remain separate CLI/MCP paths.

The browser enforces a 1 GiB CPU allocation profile and rejects the model before
execution when its estimated peak exceeds that cap. The estimate accounts for
selected checkpoint files, resident embeddings, a layer of weights, workspace,
and a 64 MiB reserve. It is an allocation estimate, not a measurement of total
browser memory. GPT-2 `openai-community/gpt2` estimates about 807 MB under this
profile. The Dense v1 WebGPU path retains its separate 512 MiB application-owned
GPU allocation cap; this does not measure total free VRAM.

The typed-array tokenizer was compared with Transformers on seven text cases,
including Unicode, whitespace, contractions, newlines, and the end-of-text
token. CPU logits on the pinned checkpoint differed by at most `0.0003052` for
the tested four-token prompt; top-five token IDs matched. Longer prompts also
passed the recorded numerical tolerance. This comparison supports the tested
GPT-2 CPU path only; it does not establish physical-GPU behavior or optimizer
quality. See [the current verification matrix](../testing/verification-matrix.md).

The Workbench uses the shared `ModelReport` and `estimateModelMemory` contracts when a config is present. It reports weights, KV cache, activation, hook, and overhead terms for batch size 1 and a planning context capped at 128 tokens (or a smaller configured context). An inline note shows the batch size, context, and overall estimator assumptions before the **How this estimate is calculated** disclosure, which lists the overall and per-term assumption strings. The result is labeled as a planning estimate, not measured device capacity or a fit guarantee. Unknown terms stay unknown. Without a config, the Workbench can show its bounded Safetensors structure but keeps the ModelSpec-based estimate unknown; it does not infer architecture fields. A family report status is metadata evidence only. Browser execution is limited to the GPT-2 CPU comparison and Dense v1 WebGPU paths described above. For a supported Dense model, a memory estimate can still produce an `unknown_device` verdict because WebGPU does not report total free GPU memory.

From the empty state, **Try bundled dense fixture** checks the current browser's WebGPU capability and runs the included deterministic two-layer fixture when supported. It does not download or load checkpoint files; its output is an execution example, not a pretrained-model result.

## Browser runtime report

Selecting **Enable browser testing** asks the worker to report WebGPU availability, adapter information exposed by the browser, adapter limits, WebGPU specification defaults, and the `shader-f16` feature. Every value is tagged as measured, reported, default, or unknown. Adapter limits and specification defaults appear separately.

The same action runs a fixed 64 × 64 matrix multiplication and a tiny, seeded, one-head causal reference-model prefill when the browser can create a WebGPU device. Alter reports measured GFLOP/s for the matrix workload and measured tokens/s for that tiny prefill in the current session. Both use generated weights and tokens, not selected model files; the prefill rate does not predict the selected model's speed. The complete configuration and interpretation are in [device probes and benchmarks](device-and-benchmarks.md).

The report does not show total free GPU memory. WebGPU exposes per-resource limits, so those limits cannot establish that all model allocations will fit together. A model estimate is shown separately from that device information. A supported Dense v1 model can still receive an `unknown_device` fit verdict when the browser cannot report a total memory budget. A model without the GPT-2 CPU or Dense v1 execution path remains metadata-only in this browser. The static workbench does not probe a local Python runner, system RAM, CUDA, or MPS.

Fixed execution guards remain active, including `MAX_MODEL_BYTES`, `MAX_DENSE_SAFETENSORS_WEIGHT_BYTES`, and `CONSERVATIVE_GPU_BUDGET_BYTES`. The Workbench keeps their names and current values available under **Current safety guards**; they are application safeguards, not readings from the device. The 512 MiB value is not shown as total device memory.

After a web build, install the pinned Playwright Chromium build with `npm run test:browser:install -w @alter/web`. For the layout/accessibility matrix without running a GPU probe or benchmark, run `ALTER_SKIP_RUNTIME_PROBE=1 npm run test:browser -w @alter/web`. This visits Landing and Workbench at 320, 375, 768, 1024, 1280, and 1920 pixel widths (12 route/viewport cases in light mode), checks horizontal overflow and visible controls, and runs axe WCAG 2.0/2.1 A/AA on each case. It also confirms that native model and artifact file inputs stay visually hidden and that the bundled fixture action appears in the empty Workbench. The default `npm run test:browser -w @alter/web` additionally activates the browser runtime report and its fixed probe. The current styles implement light mode only. Set `ALTER_BROWSER_CHANNEL=chrome` to use an installed Google Chrome instead of Playwright's downloaded Chromium.

When tensor statistics are requested for multiple tensors in quick succession, the workbench only displays the newest request's result. Replacing the selected model invalidates any pending statistics request, so a late response from the previous selection is ignored.

## Export and privacy

An experiment artifact can be downloaded from the result view. The artifact contains model identity/fingerprint, evaluation configuration, intervention, measurements, elapsed time, and limitations. It does not embed the selected weight files. Nothing is sent to the static website host.

An accepted Dense v1 optimization also offers a separate optimized Safetensors download. The export contains the Dense graph and modified weights, not the supplied evaluation rows. This browser export does not create a GPT-2 or other Transformer checkpoint.

See [browser resource limits](resource-limits.md) and [the browser architecture](../architecture/browser.md).

## LLM-readable product guide

The public landing page links to [`/alter-ai/llms.txt`](https://rangan.xyz/alter-ai/llms.txt), a detailed text reference for the product, workbench UI, supported execution paths, privacy boundaries, resource caps, and research caveats. Its maintained source is `apps/web/llms-content.md`; `apps/web/scripts/generate-llms.mjs` regenerates the public asset before the web workspace starts in development or builds for production. Update the source guide when the implementation or support claims change. The build automates copying the maintained guide; it does not infer product behavior from code.
