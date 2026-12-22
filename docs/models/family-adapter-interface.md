# Native family adapter interface

## Scope and status

A family adapter maps a local Transformers model implementation onto Alter's versioned, family-neutral `ModelSpec` and canonical hook vocabulary. It separates architecture-specific module paths from the labels used by analysis tools.

The implementation and deterministic fixture suite are currently under review in [Alter PR #9](https://github.com/Aule-Labs/alter/pull/9). Its latest CI failure is being corrected. Treat fixture parity as **pending CI** until the current PR head passes its required native checks. The fixtures are small, synthetic reference models; they are not pretrained checkpoints. This adapter layer does not enable native experiment metrics or interventions for Llama, Mistral, Qwen2, or GPT-NeoX/Pythia.

## Contract

The Python protocol is `FamilyAdapter` in `packages/engine/src/alter_engine/family_adapters.py`:

- `detect(spec)` checks a serialized or typed `ModelSpec` against the adapter's family ID and accepted `modelType`. Detection routes metadata; it does not certify a checkpoint or advertise inference.
- `load(weights, device="cpu", max_model_bytes=10 * 1024**3)` accepts a local model directory. `load_local` performs the same operation. The loader reads Safetensors metadata before construction, checks the model-size and estimated memory budgets, then calls Transformers with `local_files_only=True`, `trust_remote_code=False`, and `use_safetensors=True`. The default per-model file cap is 10 GiB; the estimated CPU construction budget is capped at 32 GiB and is also checked against available host memory. PyTorch and Transformers are optional native dependencies.
- `hooks` exposes a mapping from each canonical name to a `HookBinding`. A binding records its capture site (`module-input`, `module-output`, or `model-output`), module path, whether that path is layer-scoped, and any tuple index or output field needed to extract a tensor.
- `verify(reference, candidate, input_ids, ...)` and `verify_pair(...)` run both models on the same input and compare the logits and every canonical hook. By default, maximum absolute error must be at most `1e-6`, and the top-five token sets must agree at every sequence position. The verifier returns these errors, agreement, tolerance, and pass result; it does not infer pretrained support from a fixture result.

The verifier is bounded to batch size 1 and at most 128 input tokens. Hook captures are capped at 256 MiB; attention-pattern captures have a separate 128 MiB bound. Hook handles are removed in a `finally` path. The loader rejects remote URLs and disables model-provided code. Unsupported or missing layout data must fail explicitly; an adapter must not silently guess module paths.

## Canonical hooks

`packages/shared/src/model-spec.ts` is the shared schema source. The native mirror is `packages/engine/src/alter_engine/model_spec.py`. Schema version `1.0` defines these ten names:

| Hook | Scope and capture point | Shape |
| --- | --- | --- |
| `embed` | Model: after token and position embeddings are combined | `[batch, sequence, hidden_size]` |
| `resid_pre` | Layer: residual stream entering the layer, before attention | `[batch, sequence, hidden_size]` |
| `attn_in` | Layer: after attention input normalization, before Q/K/V projections | `[batch, sequence, hidden_size]` |
| `attn_out` | Layer: attention aggregation and output projection, before residual addition | `[batch, sequence, hidden_size]` |
| `attn_pattern` | Layer: normalized attention probabilities, before value aggregation | `[batch, attention_heads, query_sequence, key_sequence]` |
| `mlp_in` | Layer: after MLP input normalization, before its input projection | `[batch, sequence, hidden_size]` |
| `mlp_out` | Layer: MLP output projection, before residual addition | `[batch, sequence, hidden_size]` |
| `resid_post` | Layer: residual stream after the layer's residual additions | `[batch, sequence, hidden_size]` |
| `ln_final` | Model: after final normalization, before output projection | `[batch, sequence, hidden_size]` |
| `logits` | Model: after the output projection | `[batch, sequence, vocab_size]` |

Layer captures use keys such as `attn_out:0`; model-level captures use the bare hook name. Each family supplies its own explicit path table. GPT-2 uses `transformer.h.{layer}` and its fused attention module; Llama-style modules use `model.layers.{layer}`; GPT-NeoX uses `gpt_neox.layers.{layer}`. The binding table is not an intervention API.

## Verification method

`tests/native/test_family_adapters.py` creates tiny local Safetensors fixtures from one in-memory Transformers reference per case, assigns deterministic synthetic parameter values, and compares the local adapter with that reference. The fixture manifest pins each configuration, config and weight SHA-256, fixed prompt token IDs, selected expected hook values, and final-position logits. The suite includes GPT-2, Llama with attention bias disabled and enabled, Mistral, Qwen2 grouped-query attention at two RoPE settings, and GPT-NeoX. It checks every canonical hook, logits, top-five agreement, expected QKV bias or RoPE settings, and hook cleanup.

The verification environment is Python 3.12 with PyTorch 2.16.0 CPU-only, Transformers 4.57.6, Safetensors 0.8.0, and tokenizers 0.22.2, as pinned in `packages/engine/requirements-verification.txt`. The full native test runner requires Python 3.12 or newer. This synthetic parity suite does not check pretrained tokenizer behavior, checkpoint conversion, quantized weights, long contexts, mixture-of-experts layouts, interventions, GPU parity, or performance.

## Capability boundary

The public native capability report remains authoritative. GPT-2 is the only family with existing native baseline inference, supported metrics, and interventions. The other adapter fixtures test only local loader and hook parity. Do not describe Llama, Mistral, Qwen2, or GPT-NeoX/Pythia as inference-supported until pretrained-checkpoint parity and the separate execution gates pass. API-only or closed models and cloud inference are outside this local adapter contract.
