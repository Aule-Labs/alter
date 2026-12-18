# Prior art

Research checked 2026-12-18. Alter’s initial scope combines static local model inspection, bounded controlled tests, artifact validation, browser-local inspection, CLI automation, and MCP orchestration. Existing tools cover important subsets. This integration is a packaging and workflow distinction, not a claim of methodological novelty.

The requested SimAPI and Nomo source reviews and resulting architecture decisions are recorded in [implementation references](implementation-references.md).

## Existing interpretability systems

TransformerLens exposes named transformer hook points for activation caching, editing, ablation, and patching. Its hook context handles temporary hook cleanup, and its activation cache supports selective capture. This makes it a useful reference for how to expose interventions without mutating model code. Alter should reuse a mature hook library for compatible native transformer architectures when the dependency and model conversion costs remain acceptable. [TransformerLens hook system](https://github.com/TransformerLensOrg/TransformerLens/blob/main/docs/source/content/hook_system.md)

NNsight provides local access to model activations and interventions, with remote execution available through NDIF. It demonstrates a general tracing interface across PyTorch models. Alter can initially keep a narrower supported GPT-2 interface and local resource accounting, then evaluate a backend adapter instead of duplicating general tracing infrastructure. [NNsight documentation](https://nnsight.net/), [NNsight trace implementation guide](https://github.com/ndif-team/nnsight/blob/main/docs/usage/trace.md)

ACDC formalizes a task- and metric-specific approach to identifying circuit edges through activation patching and automated edge pruning. Its reported GPT-2 Small Greater-Than result uses a curated task and manually studied circuit as an evaluation target. Alter’s bounded component ablation scan is a materially narrower discovery aid. It does not constitute automated circuit discovery. [ACDC paper](https://arxiv.org/abs/2304.14997), [NeurIPS paper record](https://proceedings.neurips.cc/paper_files/paper/2023/hash/34e1dbe95d34d7ebaf99b9bcaeb5b2be-Abstract-Conference.html), [ACDC implementation](https://github.com/ArthurConmy/Automatic-Circuit-Discovery)

## Model runtimes and file formats

PyTorch modules expose forward hooks for observing and modifying intermediate outputs. Hugging Face Transformers supplies model and tokenizer loading for supported architectures. These native libraries are appropriate for the first causal-experiment backend because they expose intermediate computation and can run locally. Alter must keep model loading bounded and document architecture support rather than presenting arbitrary checkpoint compatibility. [PyTorch module hooks](https://pytorch.org/docs/stable/generated/torch.nn.Module.html), [Transformers model documentation](https://huggingface.co/docs/transformers/models)

Safetensors supplies a documented, non-pickle tensor serialization format and metadata header. Header validation and tensor-range checking should happen before mapping or reading tensor data. Safetensors inspection alone does not provide executable model architecture or tokenizer configuration. [Safetensors format](https://github.com/huggingface/safetensors/blob/main/README.md)

ONNX Runtime Web supports WASM, WebGL, WebGPU, and WebNN execution paths, with provider-specific operator coverage. Transformers.js runs supported models in browser environments through ONNX Runtime and provides WebGPU device selection. These libraries demonstrate browser inference feasibility, but a general inference wrapper does not automatically expose the causal intervention points Alter needs. Alter’s initial browser support must be judged from its implemented operator graph and instrumented operations. [ONNX Runtime Web guide](https://onnxruntime.ai/docs/tutorials/web/), [ONNX Runtime WebGPU provider](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html), [Transformers.js documentation](https://huggingface.co/docs/transformers.js)

## Initial engineering choices

- Reuse native model execution and hook machinery where the supported architecture allows it. Keep Alter-specific work in safe model inspection, resource budgets, experiment contracts, reproducible comparisons, and interface integration.
- Treat Safetensors metadata parsing, tensor statistics, execution, and causal conclusions as separate capabilities.
- Use WebGPU only for operations with a verified shader/backend path. Report unsupported architecture/operator coverage clearly.
- Start with defined evaluation metrics and bounded ablations. Add patching or circuit discovery only when their interventions and reference tests are implemented.
- Do not assert novelty, capability removal, general neuron meaning, or inference speed gains from ablation measurements.

## Benchmark for the first release

Use a deterministic tiny fixture to test baseline, intervention, and metric arithmetic. Where local dependencies and model availability permit, use one bounded run on a supported GPT-2 checkpoint with short prompts and an explicit target-token metric. Report each numerical result with the exact checkpoint, backend, input set, intervention location, runtime, and tolerances. The real-model result complements unit fixtures and does not establish broad mechanistic conclusions.
