# Research and implementation limitations

Alter’s initial measurements depend on supported model structure, backend correctness, tokenizer behavior, prompt selection, target metric, and intervention location. A single ablation result is conditional evidence, not a complete explanation of a model.

Static tensor inspection establishes shapes, data types, counts, sampled statistics, and fingerprints. It cannot establish a tensor’s behavioral function by itself.

Target-token probability is sensitive to tokenization and context. A target string must be mapped unambiguously to the evaluated token or rejected. Results from a small selected example set may not generalize. Discovery and verification examples should be separate.

Interventions can change multiple downstream activations and may induce out-of-distribution internal states. Zeroing a component is a useful controlled manipulation, but it does not prove the model has lost a capability. Redundancy and interactions can make joint effects non-additive.

WebGPU availability, browser resource limits, shader precision, supported operators, and memory pressure vary by device and browser. A reported memory estimate is not a guarantee of safe allocation. Browser model bytes must be capped before data is loaded, and transient runtime allocations need separate bounded accounting.

Safetensors weights do not by themselves include a runnable architecture or tokenizer. Initial architecture support is restricted to the formats and model families that the implementation explicitly validates and executes. Unsupported formats must fail clearly.

No speed improvement follows automatically from masking or ablation. Parameter count, file size, memory use, and latency only change when the implementation and measurement demonstrate those effects.
