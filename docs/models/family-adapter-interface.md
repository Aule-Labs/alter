# Native family adapter interface

## Scope and status

A family adapter maps a local Transformers model implementation onto Alter's versioned, family-neutral `ModelSpec` and canonical hook vocabulary. It separates architecture-specific module paths from the labels used by analysis tools.

The implementation and deterministic fixture suite merged in [Alter PR #9](https://github.com/Aule-Labs/alter/pull/9) at `54b1b2e`; the pushed source head was `6195094`. Exact-head GitHub CI run [51127354079](https://github.com/Aule-Labs/alter/actions/runs/51127354079) passed both required jobs. That historical run covered loader and hook comparisons only. The current local work adds CPU-only Llama baseline and limited intervention tests with a tiny randomly initialized fixture; no pretrained Llama checkpoint or quality improvement has been verified. Mistral, Qwen2, and GPT-NeoX/Pythia remain fixture-parity only.

## Contract

The Python protocol is `FamilyAdapter` in `packages/engine/src/alter_engine/family_adapters.py`:

- `detect(spec)` checks a serialized or typed `ModelSpec` against the adapter's family ID and accepted `modelType`. Detection routes metadata; it does not certify a checkpoint or advertise inference.
- `load(weights, device="cpu", max_model_bytes=10 * 1024**3)` accepts a local model directory. `load_local` performs the same operation. Native loading rejects GPU device names before model allocation. The loader reads Safetensors metadata before construction, checks the model-size and estimated CPU-memory budgets, then calls Transformers with `local_files_only=True`, `trust_remote_code=False`, and `use_safetensors=True`. The default maximum model-byte budget is 10 GiB. Before construction, the loader measures available host RAM with `os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")`; if that source is unavailable or invalid, it falls back to `psutil.virtual_memory().available`. The optional native extra declares `psutil>=5.9.8,<8`; the pinned verification environment uses psutil 7.2.2. If neither source reports a positive available-memory value, loading fails closed with `MEMORY_BUDGET_EXCEEDED`. The CPU construction budget is `min(measured available RAM, 32 GiB)`. PyTorch, Transformers, and psutil are optional native dependencies.
- `hooks` exposes a mapping from each canonical name to a `HookBinding`. A binding records its capture site (`module-input`, `module-output`, or `model-output`), module path, whether that path is layer-scoped, and any tuple index or output field needed to extract a tensor.
- `verify(reference, candidate, input_ids, ...)` and `verify_pair(...)` run both models on the same input and compare the logits and every canonical hook. By default, maximum absolute error must be at most `1e-6`, and the top-five token sets must agree at every sequence position. The verifier returns these errors, agreement, tolerance, and pass result; it does not infer pretrained support from a fixture result.

The verifier is bounded to batch size 1 and at most 128 input tokens. Hook captures are capped at 256 MiB; attention-pattern captures have a separate 128 MiB bound. Hook handles are removed in a `finally` path. The loader rejects remote URLs and disables model-provided code. Unsupported or missing layout data must fail explicitly; an adapter must not silently guess module paths.

## Canonical hooks

GPT-2 keeps its full tested native operation set. Llama has a narrower
CPU-only path for MLP-channel ablation, attention/MLP output scaling or
ablation, and reversible one-element weight masking. Llama activation capture,
patching, attention-head ablation, and component scans remain unsupported.
These operations passed tiny fixture tests only; pretrained checkpoint parity
is unverified.

`packages/shared/src/model-spec.ts` is the shared schema source. The native mirror is `packages/engine/src/alter_engine/model_spec.py`. Schema version `1.0` defines these ten names:

| Hook | Scope | Stage | Shape | Description |
| --- | --- | --- | --- | --- |
| `embed` | Model | at the input to the first transformer layer; positional information may be combined with the token embedding or encoded in attention | `[batch, sequence, hidden_size]` | Embedding stream entering the first transformer layer. |
| `resid_pre` | Layer | at the start of a transformer layer, before its attention branch | `[batch, sequence, hidden_size]` | Residual stream entering a layer. |
| `attn_in` | Layer | after the layer's attention input normalization and before Q/K/V projections | `[batch, sequence, hidden_size]` | Normalized input to the attention projections. |
| `attn_out` | Layer | after attention aggregation and output projection, before residual addition | `[batch, sequence, hidden_size]` | Attention branch output in residual-stream width. |
| `attn_pattern` | Layer | after attention scores are normalized, before value aggregation | `[batch, attention_heads, query_sequence, key_sequence]` | Per-head attention probabilities. |
| `mlp_in` | Layer | after the layer's MLP input normalization and before its input projection | `[batch, sequence, hidden_size]` | Normalized input to the MLP branch. |
| `mlp_out` | Layer | after the MLP output projection, before residual addition | `[batch, sequence, hidden_size]` | MLP branch output in residual-stream width. |
| `resid_post` | Layer | after all residual additions in a transformer layer | `[batch, sequence, hidden_size]` | Residual stream leaving a layer. |
| `ln_final` | Model | after the final normalization and before the output projection | `[batch, sequence, hidden_size]` | Final normalized hidden state. |
| `logits` | Model | after the output projection | `[batch, sequence, vocab_size]` | Unnormalized vocabulary scores. |

Layer captures use keys such as `attn_out:0`; model-level captures use the bare hook name. Each family supplies its own explicit path table. GPT-2 uses `transformer.h.{layer}` and its fused attention module; Llama-style modules use `model.layers.{layer}`; GPT-NeoX uses `gpt_neox.layers.{layer}`. The binding table is not an intervention API.

## Verification method

`tests/native/test_family_adapters.py` creates tiny local Safetensors fixtures from one in-memory Transformers reference per case, assigns deterministic synthetic parameter values, and compares the local adapter with that reference. The fixture manifest pins each configuration, config and weight SHA-256, fixed prompt token IDs, selected expected hook values, and final-position logits. The suite includes GPT-2, Llama with attention bias disabled and enabled, Mistral, Qwen2 grouped-query attention at two RoPE settings, and GPT-NeoX. It checks every canonical hook, logits, top-five agreement, expected QKV bias or RoPE settings, and hook cleanup.

The verification environment is Python 3.12 with PyTorch 2.16.0 CPU-only, Transformers 4.57.6, Safetensors 0.8.0, and tokenizers 0.22.2, as pinned in `packages/engine/requirements-verification.txt`. The full native test runner requires Python 3.12 or newer. This synthetic parity suite does not check pretrained tokenizer behavior, checkpoint conversion, quantized weights, long contexts, mixture-of-experts layouts, interventions, GPU parity, or performance.

## Capability boundary

The public native capability report remains authoritative. GPT-2 has the full tested native operation set. Llama has the limited CPU-only path above, tested with a tiny local fixture; pretrained checkpoint parity is unverified. Mistral, Qwen2, and GPT-NeoX/Pythia fixtures test only local loader and hook parity and do not enable native experiments. API-only or closed models and cloud inference are outside this local adapter contract.
