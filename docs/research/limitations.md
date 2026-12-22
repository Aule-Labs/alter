# Research and implementation limitations

Alter’s measurements depend on supported model structure, backend correctness,
tokenizer behavior, prompt selection, target metric, and intervention location.
A single ablation result is conditional evidence, not a complete explanation of
a model.

## Model access and execution boundaries

Alter has no adapters for closed or API-only models and does not send inference
requests to hosted model APIs. It does not download model weights automatically.
Users supply files for execution. A separate, explicitly invoked metadata reader
can request a remote model’s configuration, index, and Safetensors headers over
HTTP or HTTPS. It does not fetch tensor payloads or execute the remote model.

Browser execution is limited to the deterministic bundled Dense fixture and
user-supplied `alter-dense-safetensors-v1` graphs with explicitly mapped F32
weights and biases. Graphs have two to eight Dense layers and a 32 MiB
executable-parameter limit. The browser compares a baseline with a hidden-layer
activation-scaling intervention through WebGPU. Other model architectures can be
inspected but cannot run through the browser execution path.

The native engine’s supported experiment path is local GPT-2-compatible causal
language models with a usable local tokenizer and Safetensors weights. Its
documented metrics and interventions are architecture-specific. The exercised
pretrained checkpoint path is CPU; CUDA parity and performance are not
established. The optional MCP service is a separate request and result boundary.
Its local bridge runs the model on the machine that has the files; the service is
not a cloud inference engine.

The deterministic native family-adapter fixture suite in PR #9 passed both
required GitHub Actions jobs on source head
`61950945224896f67896d820d9b76c5707de134a` (run `51127354079`). The local
native suite passed 184/184 tests, including 24 synthetic family fixture cases.
The tests establish loader and canonical-hook parity only for the named
synthetic configurations. They do not establish pretrained checkpoint
compatibility, tokenizer handling, metrics, interventions, or general support
for Llama, Mistral, Qwen2, or GPT-NeoX/Pythia. GPT-2 remains the only family
enabled for native experiments.

Metadata-only inspection reports architecture fields, tensor counts, shapes,
dtypes, storage sizes, and scoped file or header digests without loading tensor
payloads. Model-derived memory totals are estimates: unknown dimensions or
dtypes stay unknown, and an estimate does not guarantee that a device can
execute the model. Recognizing an architecture or validating a Safetensors
header does not establish runnable execution.

## Measurement and interpretation

Static tensor inspection establishes shapes, data types, counts, sampled
statistics, and fingerprints. It cannot establish a tensor’s behavioral
function by itself. Statistics over a subset of elements are samples, not
complete tensor summaries.

Target-token probability is sensitive to tokenization and context. A target
string must map unambiguously to the evaluated token or be rejected. Results
from a small selected example set may not generalize. Discovery and verification
examples should be separate.

Interventions can change multiple downstream activations and may induce
out-of-distribution internal states. Zeroing a component is a useful controlled
manipulation, but it does not prove that the model has lost a capability.
Redundancy and interactions can make joint effects non-additive.

No speed improvement follows automatically from masking or ablation. Parameter
count, file size, memory use, and latency change only when the implementation
and measurement demonstrate those effects.

## Hardware and resource limits

WebGPU availability, browser resource limits, shader precision, supported
operators, and memory pressure vary by device and browser. Browser adapter
limits are per-resource limits; browsers do not report total free GPU memory.
Alter’s GPU buffer budget covers allocations it owns, not every browser or driver
allocation. A model-derived memory estimate is not a guarantee of safe
allocation. An architecture-level estimate can guide inspection; it does not
certify that execution will fit.

Device probes report fields exposed by the browser or native operating system.
Unknown fields remain unknown. Fixed matmul and tiny prefill benchmark results
describe the measured workload in that session; they are not a general computer
score or a prediction for a selected checkpoint. Current browser evidence
includes software-WebGPU correctness tests, not physical-GPU parity or
performance. No CUDA performance result is claimed.

Browser model bytes are capped before data is read, and transient runtime
allocations have separate bounded accounting. Native experiment size, memory,
work, concurrency, and time are also bounded. These admission limits reduce
risk but cannot guarantee that every input under a limit will run successfully
on every machine.
