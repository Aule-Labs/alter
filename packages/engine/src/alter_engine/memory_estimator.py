"""Pure conservative memory estimates from model metadata and requested hooks."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from .model_spec import MODEL_SPEC_SCHEMA_VERSION, ModelSpec

MAX_SAFE_INTEGER = 2**53 - 1
DTYPE_BYTES: dict[str, float] = {
    "BOOL": 1, "U8": 1, "I8": 1, "U4": 0.5, "I4": 0.5,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F32": 4, "I32": 4, "U32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}
CANONICAL_HOOKS = {
    "embed", "resid_pre", "attn_in", "attn_out", "attn_pattern",
    "mlp_in", "mlp_out", "resid_post", "ln_final", "logits",
}
MODEL_LEVEL_HOOKS = {"embed", "ln_final", "logits"}


def _spec_dict(spec: ModelSpec | dict[str, Any]) -> dict[str, Any]:
    return spec.to_dict() if isinstance(spec, ModelSpec) else spec


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0 or value > MAX_SAFE_INTEGER:
        raise ValueError(f"{label} must be a positive safe integer.")
    return value


def _product(values: Iterable[int], label: str) -> int:
    result = 1
    for value in values:
        if type(value) is not int or value < 0 or (value and result > MAX_SAFE_INTEGER // value):
            raise OverflowError(f"{label} exceeds safe integer arithmetic.")
        result *= value
    return result


def _add(left: int, right: int, label: str) -> int:
    if right < 0 or left > MAX_SAFE_INTEGER - right:
        raise OverflowError(f"{label} exceeds safe integer arithmetic.")
    return left + right


def _dtype_bytes(dtype: object) -> float | None:
    return DTYPE_BYTES.get(dtype.upper()) if isinstance(dtype, str) else None


def _tensor_storage(tensor: dict[str, Any]) -> tuple[int | None, str]:
    if "byteLength" in tensor:
        byte_length = tensor["byteLength"]
        if type(byte_length) is not int or byte_length < 0 or byte_length > MAX_SAFE_INTEGER:
            raise ValueError(f"Tensor {tensor.get('name', '?')} byteLength must be a non-negative safe integer.")
        return byte_length, "exact"
    shape = tensor.get("shape")
    if not isinstance(shape, list) or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError(f"Tensor {tensor.get('name', '?')} shape must contain positive integers.")
    size = _dtype_bytes(tensor.get("dtype"))
    if size is None:
        return None, "unknown"
    return math.ceil(_product(shape, f"Tensor {tensor.get('name', '?')} shape") * size), "exact"


def _estimate_weights(tensors: list[dict[str, Any]]) -> dict[str, Any]:
    if not tensors:
        return {"bytes": None, "confidence": "unknown", "assumptions": ["No tensor descriptors were supplied."]}
    by_name = {tensor.get("name"): tensor for tensor in tensors if isinstance(tensor.get("name"), str)}
    if len(by_name) != len(tensors):
        raise ValueError("Tensor names must be unique non-empty strings.")
    total = 0
    confidences: list[str] = []
    assumptions: list[str] = []
    for tensor in tensors:
        name = tensor.get("name")
        dtype = tensor.get("dtype")
        shape = tensor.get("shape")
        if not isinstance(name, str) or not name or not isinstance(dtype, str) or not isinstance(shape, list):
            raise ValueError("Each tensor needs a name, dtype, and shape.")
        target_name = tensor.get("tiedTo")
        if target_name is not None:
            target = by_name.get(target_name)
            if target and target.get("dtype") == dtype and target.get("shape") == shape:
                continue
            assumptions.append(f"Could not apply tied-weight alias for {name}; counted it separately.")
        byte_length, confidence = _tensor_storage(tensor)
        confidences.append(confidence)
        if byte_length is not None:
            total = _add(total, byte_length, "Weight storage estimate")
    if not confidences or "unknown" in confidences:
        confidence = "unknown"
    elif "estimate" in confidences or assumptions:
        confidence = "estimate"
    else:
        confidence = "exact"
    return {"bytes": total if confidence != "unknown" else None, "confidence": confidence, "assumptions": assumptions}


def _estimate_kv(spec: dict[str, Any], context_length: int, batch_size: int, dtype_override: str | None) -> dict[str, Any]:
    layers = spec.get("numLayers")
    kv_heads = spec.get("numKvHeads")
    head_dim = spec.get("headDim")
    dtype = dtype_override or spec.get("tensorDTypes", {}).get("kvCache") or spec.get("tensorDTypes", {}).get("default")
    if not all(type(item) is int and item > 0 for item in (layers, kv_heads, head_dim)) or not dtype:
        return {"bytes": None, "confidence": "unknown", "assumptions": ["Layer count, KV head count, head dimension, or KV cache dtype is unknown."]}
    value_size = _dtype_bytes(dtype)
    if value_size is None:
        return {"bytes": None, "confidence": "unknown", "assumptions": [f"KV cache dtype {dtype} has no known storage width."]}
    count = _product((2, layers, kv_heads, head_dim, context_length, batch_size), "KV cache element count")
    byte_count = count * value_size
    if not byte_count.is_integer() or byte_count > MAX_SAFE_INTEGER:
        raise OverflowError("KV cache estimate exceeds safe integer arithmetic.")
    return {"bytes": int(byte_count), "confidence": "estimate", "assumptions": [f"Uses {kv_heads} KV heads and {dtype} KV values."]}


def _estimate_activations(spec: dict[str, Any], context_length: int, batch_size: int, dtype: str) -> dict[str, Any]:
    hidden = spec.get("hiddenSize")
    intermediate = spec.get("intermediateSize")
    heads = spec.get("numAttentionHeads")
    value_size = _dtype_bytes(dtype)
    if not all(type(item) is int and item > 0 for item in (hidden, intermediate, heads)) or value_size is None:
        return {"bytes": None, "confidence": "unknown", "assumptions": ["Hidden size, MLP size, attention heads, or activation dtype is unknown."]}
    hidden_terms = _product((context_length, 5 * hidden + intermediate), "Activation tensor estimate")
    attention_terms = _product((heads, context_length, context_length), "Attention-score estimate")
    element_count = _product((batch_size, _add(hidden_terms, attention_terms, "Activation element estimate")), "Activation element estimate")
    byte_count = element_count * value_size
    if not byte_count.is_integer() or byte_count > MAX_SAFE_INTEGER:
        raise OverflowError("Activation estimate exceeds safe integer arithmetic.")
    return {
        "bytes": int(byte_count),
        "confidence": "estimate",
        "assumptions": ["Estimates one layer's residual, Q/K/V, MLP intermediate, and dense attention-score workspace at the selected context; implementation-specific workspace may differ."],
    }


def _hook_elements(name: str, spec: dict[str, Any], context_length: int, batch_size: int) -> int | None:
    hidden = spec.get("hiddenSize")
    if name in {"embed", "ln_final"} or name in CANONICAL_HOOKS - {"attn_pattern", "logits"}:
        return _product((batch_size, context_length, hidden), f"Hook {name}") if type(hidden) is int else None
    if name == "logits":
        vocab = spec.get("vocabSize")
        return _product((batch_size, context_length, vocab), "Hook logits") if type(vocab) is int else None
    if name == "attn_pattern":
        heads = spec.get("numAttentionHeads")
        return _product((batch_size, heads, context_length, context_length), "Hook attn_pattern") if type(heads) is int else None
    return None


def _estimate_hooks(spec: dict[str, Any], hooks: list[dict[str, Any]], context_length: int, batch_size: int, activation_dtype: str) -> dict[str, Any]:
    if not hooks:
        return {"bytes": 0, "confidence": "exact", "assumptions": ["No activation hooks requested."]}
    value_size = _dtype_bytes(activation_dtype)
    if value_size is None:
        return {"bytes": None, "confidence": "unknown", "assumptions": [f"Hook capture dtype {activation_dtype} has unknown storage width."]}
    total = 0
    assumptions: list[str] = []
    seen: set[tuple[str, int | None]] = set()
    layers_available = spec.get("numLayers")
    for hook in hooks:
        name = hook.get("name")
        if name not in CANONICAL_HOOKS:
            raise ValueError(f"Unsupported canonical hook {name}.")
        layer_count = hook.get("layerCount")
        if name not in MODEL_LEVEL_HOOKS:
            if layer_count is None:
                layer_count = layers_available
            if type(layer_count) is not int or layer_count <= 0 or (type(layers_available) is int and layer_count > layers_available):
                return {"bytes": None, "confidence": "unknown", "assumptions": [f"Layer count required for hook {name} is unknown or invalid."]}
        else:
            layer_count = None
        key = (name, layer_count)
        if key in seen:
            continue
        seen.add(key)
        elements = _hook_elements(name, spec, context_length, batch_size)
        if elements is None:
            return {"bytes": None, "confidence": "unknown", "assumptions": [f"Dimensions required for hook {name} are unknown."]}
        if layer_count is not None:
            elements = _product((elements, layer_count), f"Hook {name} layer storage")
        byte_count = math.ceil(elements * value_size)
        total = _add(total, byte_count, "Hook storage estimate")
        captures = layer_count if layer_count is not None else 1
        assumptions.append(f"{name} stores {captures} capture{'s' if captures != 1 else ''} at {activation_dtype}.")
    return {"bytes": total, "confidence": "estimate", "assumptions": assumptions}


def estimate_model_memory(
    model_spec: ModelSpec | dict[str, Any],
    tensors: Iterable[dict[str, Any]],
    context_length: int,
    *,
    batch_size: int = 1,
    kv_cache_dtype: str | None = None,
    activation_dtype: str = "F32",
    hooks: Iterable[dict[str, Any]] = (),
    overhead_multiplier: float = 1.2,
) -> dict[str, Any]:
    """Estimate memory without reading files or touching a runtime device.

    Tensor ``byteLength`` values are exact when supplied by a validated header.
    Dtype-derived values and all runtime terms are estimates.
    """
    if type(context_length) is not int or context_length <= 0 or context_length > MAX_SAFE_INTEGER:
        raise ValueError("context_length must be a positive safe integer.")
    _positive_int(batch_size, "batch_size")
    if type(overhead_multiplier) not in {int, float} or not math.isfinite(overhead_multiplier) or not 1 <= overhead_multiplier <= 4:
        raise ValueError("overhead_multiplier must be between 1 and 4.")
    spec = _spec_dict(model_spec)
    tensor_list = list(tensors)
    hook_list = list(hooks)
    weights = _estimate_weights(tensor_list)
    kv_cache = _estimate_kv(spec, context_length, batch_size, kv_cache_dtype)
    activations = _estimate_activations(spec, context_length, batch_size, activation_dtype)
    hook_memory = _estimate_hooks(spec, hook_list, context_length, batch_size, activation_dtype)
    base_terms = {"weights": weights, "kvCache": kv_cache, "activations": activations, "hooks": hook_memory}
    unknown_base_terms = [name for name, term in base_terms.items() if term["bytes"] is None]
    if unknown_base_terms:
        overhead = {"bytes": None, "confidence": "unknown", "assumptions": ["Overhead bytes are unknown until every base memory term is known."]}
    else:
        base_bytes = sum(term["bytes"] for term in base_terms.values())
        raw_overhead = base_bytes * (float(overhead_multiplier) - 1)
        if not math.isfinite(raw_overhead) or raw_overhead > MAX_SAFE_INTEGER:
            raise OverflowError("Memory overhead estimate exceeds safe integer arithmetic.")
        overhead_bytes = math.ceil(raw_overhead)
        overhead = {"bytes": overhead_bytes, "confidence": "estimate", "assumptions": [f"Adds {overhead_bytes} bytes using multiplier {overhead_multiplier}."]}
    terms = {**base_terms, "overhead": overhead}
    unknown_terms = [name for name, term in terms.items() if term["bytes"] is None]
    total_bytes: int | None = None
    if not unknown_terms:
        total_bytes = sum(term["bytes"] for term in terms.values())
        if total_bytes > MAX_SAFE_INTEGER:
            raise OverflowError("Total memory estimate exceeds safe integer arithmetic.")
    return {
        "schemaVersion": MODEL_SPEC_SCHEMA_VERSION,
        **terms,
        "overheadMultiplier": float(overhead_multiplier),
        "totalBytes": total_bytes,
        "assumptions": [
            f"Overhead multiplier {overhead_multiplier} is a heuristic, not a device guarantee.",
            "Memory is estimated for the requested batch and context; allocator, runtime, and driver allocations can differ.",
        ],
        "unknownTerms": unknown_terms,
    }
