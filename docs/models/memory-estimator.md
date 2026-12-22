# Model-derived memory estimate

`estimateModelMemory` in `@alter/shared` and `estimate_model_memory` in the
Python engine are pure functions. They accept a `ModelSpec`, validated tensor
descriptors, context length, batch size, optional cache/activation dtypes, and
the requested canonical hooks. They do not read files or inspect a device.

The returned object breaks storage into these terms:

| Term | Calculation | Confidence |
| --- | --- | --- |
| Weights | Sum of validated header byte lengths, or `element_count × dtype_bytes` when the descriptor has no byte length | Exact when dtype width is known; unknown otherwise |
| KV cache | `2 × layers × KV heads × head_dim × context × batch × bytes_per_value` | Estimate |
| Activations | `batch × [context × (5 × hidden_size + intermediate_size) + query_heads × context²] × activation_bytes`, as a one-layer workspace estimate | Estimate |
| Hooks | Requested hook shape multiplied by capture layers and activation bytes; `attn_pattern` uses `batch × query_heads × context²` | Estimate when captures are requested, exact zero when none are requested |
| Overhead | `ceil(sum(base terms) × (overhead_multiplier − 1))`; default multiplier is `1.2` | Estimate |

The KV formula uses `numKvHeads`, so grouped-query attention reduces the
cache estimate when KV-head count is smaller than query-head count. Tied
weights count once only when a tensor descriptor explicitly names a matching
`tiedTo` target with the same shape and dtype; the estimator does not guess
aliases from architecture names.

An unknown dimension or dtype leaves the affected term unknown and makes the
combined total unknown. The total is a model-derived estimate only. It does
not claim that a browser, GPU, or native process has enough available memory;
device capability and per-resource limits are separate inputs to later
verdict logic.
