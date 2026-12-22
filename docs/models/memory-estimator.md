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
cache estimate when KV-head count is smaller than query-head count. An
explicit `num_key_value_heads` value takes precedence. For config fields that
are absent, the metadata reader follows the pinned Transformers 4.57.6 config
semantics: GPT-2, GPT-NeoX/Pythia, and Llama use the query-head count; Mistral
and Mixtral use 8; Qwen2 uses 32. A default that is greater than the query
count or does not divide it leaves the KV-head count unknown. Other or
ambiguous families remain unknown. These are metadata defaults, not evidence
that Alter can execute the family. The reference definitions are the pinned
[GPT-2](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gpt2/configuration_gpt2.py),
[GPT-NeoX](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/gpt_neox/configuration_gpt_neox.py),
[Llama](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/configuration_llama.py),
[Mistral](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/mistral/configuration_mistral.py),
[Mixtral](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/mixtral/configuration_mixtral.py), and
[Qwen2](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen2/configuration_qwen2.py)
configuration classes.

Weights count once when a validated descriptor's `tiedTo` graph reaches a
matching target with the same shape and dtype. Self-links and cycles are
rejected. An explicit matching `tiedTo` relationship remains exact metadata
evidence. When `ModelSpec.tiedEmbeddings` is true, the estimator can also
deduplicate these known name pairs when both descriptors match:
GPT-2 `transformer.wte.weight` → `lm_head.weight`; GPT-NeoX/Pythia
`gpt_neox.embed_in.weight` → `embed_out.weight`; and Llama, Mistral, or Qwen2
`model.embed_tokens.weight` → `lm_head.weight`. It does not infer other pairs.
For a matching name pair without an explicit alias edge, it subtracts one
matching tensor but marks confidence as `estimate` and reports that it assumes
the config's `tie_word_embeddings` declaration corresponds to a resident
parameter alias; metadata cannot verify object sharing in a runtime. If a
named pair is incomplete or mismatched, or only an aggregate descriptor is
available, it counts every supplied byte and marks the weight term as an
estimate.

An unknown dimension or dtype leaves the affected term unknown and makes the
combined total unknown. The total is a model-derived estimate only. It does
not claim that a browser, GPU, or native process has enough available memory;
device capability and per-resource limits are separate inputs to later
verdict logic.
