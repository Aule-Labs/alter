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

Browser execution has two separate supported paths. Dense v1 uses the
deterministic bundled fixture or user-supplied `alter-dense-safetensors-v1`
graphs with explicitly mapped F32 weights and biases, two to eight Dense
layers, and a 32 MiB executable-parameter limit. The browser compares a
baseline with a hidden-layer activation-scaling intervention through WebGPU
and has a bounded optimization/export path under a 512 MiB Alter-owned
allocation budget. GPT-2 uses a CPU-only path for one prompt and one
residual-scale comparison, capped at 128 tokens and an estimated 1 GiB CPU
allocation. That path does not search candidates or export Transformer
checkpoints. Other model architectures can be inspected but cannot run through
the browser execution path.

The native engine’s full tested experiment path is local GPT-2-compatible
causal language models with a usable local tokenizer and Safetensors weights.
A separate Llama path supports a limited set of CPU interventions and next-token
metrics, verified only with a tiny randomly initialized fixture. Pretrained
Llama parity and quality improvement are unverified. Mistral, Qwen2, and
GPT-NeoX/Pythia remain inspection and fixture-parity only. Native execution and
benchmarks are CPU-only; CUDA and MPS requests fail before model allocation.
The optional MCP service is a separate request and result boundary. Its local
bridge runs the model on the machine that has the files; the service is not a
cloud inference engine.

The deterministic native family-adapter fixture suite in PR #9 passed both
required GitHub Actions jobs on source head
`61950945224896f67896d820d9b76c5707de134a` (run `51127354079`). That historical
run established loader and canonical-hook parity only. The current local
changes add fixture-tested Llama baseline and limited intervention execution.
Those tests do not establish pretrained checkpoint compatibility, tokenizer
handling on a pretrained Llama checkpoint, or model-quality improvement.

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

## Autonomous optimizer evidence

The current optimizer is a narrow GPT-2 CPU implementation. It searches a
deterministic pool of at most eight MLP-channel, attention-head,
layer-contribution, and activation-scaling candidates. Development results
rank proposals; one final held-out run evaluates the cumulative proposal and
named regression sets. The optimizer requires its configured minimum effect,
regression limits, a paired sign-flip p-value, and a one-sided paired-bootstrap
lower bound to pass before accepting the intervention configuration.

The paired sign-flip test assumes independent paired differences with a
sign-symmetric null; the paired bootstrap assumes evaluation examples are
independent draws from the target population. Non-independent, clustered, or
convenience samples can invalidate those interpretations. Small sample counts
may leave support unverified. JCS payload digests and exact row-disjointness
help identify the data supplied to the engine, but the engine cannot validate
that a benchmark is trusted or that its split provenance is independent.

Fixture tests verify engine mechanics; they do not demonstrate a pretrained
improvement. One pinned GPT-2 run passed the configured held-out
correct-answer-marker probability gate on 80 WinoGrande examples: `0.011522`
baseline to `0.020230` modified, lift `+0.008708`, one-sided `p=0.000244`,
and lower bound `+0.005617`. The held-out ARC-Challenge regression set of 18
examples improved by `0.002304` under a `0.02` maximum-worsening limit. An
exact rerun matched the metrics, selected edits, and exported checkpoint
hashes.

The gate was changed to `+0.001` after a 48-example pilot. Across the five
gate-bearing public optimizer runs, the accepted run's Bonferroni-adjusted
p-value is `0.001220`. The result remains conditional: the paired sign-flip
test assumes sign-symmetric paired deltas, and the bootstrap assumes
independent examples. A future replication with the gate locked before any
pilot would provide stronger confirmation.

The separate answer-accuracy check found no change: 50/80 WinoGrande and 4/18
ARC answers were correct before and after, with zero paired prediction changes.
The passed objective is correct-answer-marker probability, not answer
accuracy, factuality, hallucination reduction, reasoning, calibration, or
general capability improvement. The earlier WinoGrande and ARC test candidates
were rejected by their `+0.01` gates; a 48-example run at `+0.01` and another
48-example run at `+0.001` were also rejected. Protocols, selected IDs, data
hashes, result/export summaries, and the local replay script are in the
[experiment bundle](experiments/2026-12-26-gpt2-public-evaluation/README.md).

Native export now writes a complete modified GPT-2 Safetensors checkpoint,
tokenizer files, and a versioned history sidecar. It verifies reload against
the runtime intervention stack, preserves the source checkpoint, and binds
the sidecar to exact request/result file hashes. The actual pretrained export
was independently reloaded and had maximum logit difference `0.0` at
tolerance `1e-5`. The native CLI can restore the exact original checkpoint to
a new directory after verifying the original, optimized checkpoint, and
history chain; a pretrained restore was then independently executed through
the GPT-2 evaluator. The browser Workbench can run a separate GPT-2 CPU
comparison with one residual-scale change, but cannot invoke native
multi-iteration optimization or export a GPT-2 checkpoint. Removing one
history entry and reevaluating the shortened stack are not implemented. The
full product acceptance criteria remain open.

## Hardware and resource limits

WebGPU availability, browser resource limits, shader precision, supported
operators, and memory pressure vary by device and browser. Browser adapter
limits are per-resource limits; browsers do not report total free GPU memory.
Alter’s GPU buffer budget covers allocations it owns, not every browser or driver
allocation. A model-derived memory estimate is not a guarantee of safe
allocation. An architecture-level estimate can guide inspection; it does not
certify that execution will fit.

Device probes report CPU/host fields exposed by the browser or native operating
system. The native probe does not query CUDA or MPS, and native execution is
CPU-only. Browser WebGPU reports per-resource limits but not total free GPU
memory. The browser's 512 MiB budget covers Alter-owned buffers only; browser
and driver allocations outside that tracker are not measured. Fixed CPU
matmul and tiny prefill benchmark results describe only the measured workload
in that session. Current browser evidence includes software-WebGPU correctness
tests, not physical-GPU parity or performance.

Browser model bytes are capped before data is read, and transient runtime
allocations have separate bounded accounting. Native experiment size, memory,
work, concurrency, and time are also bounded. These admission limits reduce
risk but cannot guarantee that every input under a limit will run successfully
on every machine.
