# Browser architecture

The browser application is a static React/Vite site. It loads selected files from the user's device through file inputs. It does not upload model files to the website or call a hosted inference service. The Tier 0 metadata reader can also inspect an explicitly supplied HTTP or HTTPS URL by fetching bounded config/index JSON and Safetensors headers with Range requests; it rejects servers that ignore the byte ranges and never downloads tensor payloads.

`@alter/webgpu` validates Safetensors headers and tensor metadata, estimates memory, and owns the WebGPU runner. Long file parsing and experiment work run in a Web Worker. The worker reports bounded progress and accepts cancellation. GPU buffers are tracked and released through a single allocation tracker.

Browser execution is intentionally narrow. Safetensors are executable only when paired with `config.json` for `alter-dense-safetensors-v1`: a two-to-eight-layer dense graph, F32 row-major weights and biases, ReLU or no hidden activation, and an unactivated final logits layer. Executable parameter tensors are limited to 32 MiB. Other valid Safetensors files can be inspected but are not presented as runnable models.

The experiment runs a baseline forward pass and a modified pass with one hidden-layer activation scaling intervention, then compares the selected output's softmax probability. This demonstrates a controlled computation on the selected local weights; it does not claim broad language-model support or causal feature discovery.

The WebGPU device probe reports adapter constraints and features with explicit unknown values. A separate fixed-workload benchmark measures F32 matmul throughput and a tiny synthetic causal-model prefill; neither result predicts the performance of a selected model. See [device probes and benchmarks](../browser/device-and-benchmarks.md) for the workload and verification limits.

The hosting site only serves static assets. A production build emits a directly addressable `/alter-ai/workbench/` route and `/alter-ai/llms.txt`.

See [workbench usage](../browser/workbench.md), [resource limits](../browser/resource-limits.md), and [research limitations](../research/limitations.md).
