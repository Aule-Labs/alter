"""CPU-only, bounded-memory Safetensors weight comparison.

The public API matches tensors strictly by name and streams selected payloads
one tensor at a time. Reports summarize weight geometry; they do not explain
model behavior or predict merge quality.
"""

from __future__ import annotations

import fnmatch
import math
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import regex as timeout_regex

from ._weight_sources import (
    MAX_HEAD_SLICES,
    AnalysisLimits,
    TensorCheckpoint,
    TensorDescriptor,
    analysis_limits,
    open_sources,
)
from .errors import EngineError

SCHEMA_VERSION = "1.0"
OPERATION = "weight-diff"
DEFAULT_NOISE_FLOORS = {"F32": 1e-6, "F16": 1e-3, "BF16": 1e-2}
SUPPORTED_FLOAT_DTYPES = frozenset(DEFAULT_NOISE_FLOORS)
CANONICAL_COMPONENTS = frozenset(
    {
        "embed",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_o",
        "attn_qkv",
        "mlp_gate",
        "mlp_up",
        "mlp_down",
        "mlp",
        "norm",
        "lm_head",
        "other",
    }
)
COMPONENT_GROUPS = {
    "attn": frozenset({"attn_q", "attn_k", "attn_v", "attn_o", "attn_qkv"}),
    "mlp": frozenset({"mlp_gate", "mlp_up", "mlp_down", "mlp"}),
}
_EPSILON = 1e-12
_CHUNK_ACCOUNTING_BYTES_PER_ELEMENT = 128
MAX_HEADS_PER_CONFIG = 4096
MAX_HEAD_DIM = 4096
MAX_HEAD_SLICES_PER_TENSOR = 4096
REGEX_SEARCH_TIMEOUT_SECONDS = 0.01
MAX_TENSOR_PATTERNS = 256
MAX_TENSOR_PATTERN_LENGTH = 4096


def decode_tensor_chunk(raw: bytes, dtype: str):
    """Decode one little-endian F32/F16/BF16 chunk to NumPy float32 values.

    BF16 conversion is bit exact, including signed zero, subnormals, infinities
    and NaNs. The caller owns `raw`; F32 returns a read-only view of it.
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - packaging installs NumPy.
        raise EngineError(
            "BACKEND_UNAVAILABLE", "NumPy is required for CPU weight analysis."
        ) from exc
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise EngineError("INVALID_REQUEST", "Tensor chunks must be bytes-like.")
    width = {"F32": 4, "F16": 2, "BF16": 2}.get(dtype)
    if width is None:
        raise EngineError(
            "TENSOR_INVALID",
            f"Tensor dtype {dtype!r} cannot be decoded for weight analysis.",
        )
    if len(raw) % width:
        raise EngineError(
            "TENSOR_INVALID", "Tensor chunk length is not aligned to its dtype width."
        )
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4")
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if sys.byteorder != "little":
        raise EngineError(
            "BACKEND_UNAVAILABLE",
            "Exact BF16 decoding currently requires a little-endian host.",
        )
    words = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return np.left_shift(words, np.uint32(16)).view("<f4")


def infer_canonical_component(name: str) -> tuple[int | None, str]:
    """Map common HF/PyTorch tensor names to the stable component vocabulary."""
    layer_match = re.search(
        r"(?:^|\.)(?:layers|h|layer|blocks|block)\.(\d+)(?:\.|$)", name
    )
    layer = int(layer_match.group(1)) if layer_match else None
    lower = name.lower()
    if any(token in lower for token in ("lm_head", "output_projection", "embed_out")):
        return layer, "lm_head"
    if any(
        token in lower for token in ("embed_tokens", "word_embeddings", "wte.", "wpe.")
    ):
        return layer, "embed"
    if any(
        token in lower
        for token in (
            "layernorm",
            "layer_norm",
            "rmsnorm",
            "rms_norm",
            ".norm",
            ".ln_",
            "final_layer_norm",
        )
    ):
        return layer, "norm"
    if any(token in lower for token in ("self_attn", "attention", ".attn.")):
        if any(
            token in lower
            for token in (
                "query_key_value",
                "qkv_proj",
                "c_attn",
                "in_proj_weight",
                "qkv.weight",
            )
        ):
            return layer, "attn_qkv"
        if any(
            token in lower
            for token in (
                "q_proj",
                "query.weight",
                "query.bias",
                "q_attn.weight",
                "q_attn.bias",
                ".q_attn.",
                ".q.",
            )
        ):
            return layer, "attn_q"
        if any(token in lower for token in ("k_proj", "key.weight", "key.bias", ".k.")):
            return layer, "attn_k"
        if any(
            token in lower for token in ("v_proj", "value.weight", "value.bias", ".v.")
        ):
            return layer, "attn_v"
        if any(
            token in lower
            for token in (
                "o_proj",
                "out_proj",
                "attention.dense",
                "attn.c_proj",
                "attn.out",
            )
        ):
            return layer, "attn_o"
        return layer, "attn_qkv" if "qkv" in lower else "other"
    if any(token in lower for token in ("mlp", "feed_forward", "feedforward", "ffn")):
        if any(token in lower for token in ("gate_proj", "gate.weight", "gate.bias")):
            return layer, "mlp_gate"
        if any(
            token in lower
            for token in ("up_proj", "c_fc", "dense_h_to_4h", "fc_in", "wi_0", "wi_1")
        ):
            return layer, "mlp_up"
        if any(
            token in lower
            for token in ("down_proj", "dense_4h_to_h", "fc_out", "wo", "mlp.c_proj")
        ):
            return layer, "mlp_down"
        return layer, "mlp"
    return layer, "other"


def _valid_layer_filter(layers: Iterable[int] | None) -> frozenset[int] | None:
    if layers is None:
        return None
    if isinstance(layers, (str, bytes)):
        raise EngineError(
            "INVALID_REQUEST", "layers must be an iterable of non-negative integers."
        )
    values = tuple(layers)
    if any(type(item) is not int or item < 0 for item in values):
        raise EngineError(
            "INVALID_REQUEST", "layers must contain only non-negative integers."
        )
    return frozenset(values)


def _valid_component_filter(components: Iterable[str] | None) -> frozenset[str] | None:
    if components is None:
        return None
    if isinstance(components, str):
        values = (components,)
    else:
        values = tuple(components)
    if not values or any(not isinstance(item, str) for item in values):
        raise EngineError(
            "INVALID_REQUEST",
            "components must be a non-empty iterable of component names.",
        )
    allowed = CANONICAL_COMPONENTS | set(COMPONENT_GROUPS)
    invalid = set(values) - allowed
    if invalid:
        raise EngineError(
            "INVALID_REQUEST",
            "components contains an unknown canonical component.",
            {"components": sorted(invalid)},
        )
    return frozenset(values)


def _compile_patterns(
    patterns: Iterable[str] | None,
) -> tuple[tuple[str, Any], ...] | None:
    if patterns is None:
        return None
    if isinstance(patterns, str):
        values = (patterns,)
    else:
        collected: list[str] = []
        for item in patterns:
            if len(collected) >= MAX_TENSOR_PATTERNS:
                raise EngineError(
                    "INVALID_REQUEST",
                    "tensor_patterns cannot contain more than 256 entries.",
                    {"maxTensorPatterns": MAX_TENSOR_PATTERNS},
                )
            collected.append(item)
        values = tuple(collected)
    if not values or any(not isinstance(item, str) or not item for item in values):
        raise EngineError(
            "INVALID_REQUEST",
            "tensor_patterns must contain non-empty glob or regex patterns.",
        )
    if any(len(item) > MAX_TENSOR_PATTERN_LENGTH for item in values):
        raise EngineError(
            "INVALID_REQUEST",
            "Tensor-name patterns cannot exceed 4096 characters.",
            {"maxPatternLength": MAX_TENSOR_PATTERN_LENGTH},
        )
    compiled: list[tuple[str, Any]] = []
    for pattern in values:
        if pattern.startswith("regex:"):
            try:
                compiled.append(("regex", timeout_regex.compile(pattern[6:])))
            except timeout_regex.error as exc:
                raise EngineError(
                    "INVALID_REQUEST",
                    "tensor_patterns contains an invalid regular expression.",
                    {"reason": str(exc)},
                ) from exc
        else:
            compiled.append(("glob", pattern))
    return tuple(compiled)


def _name_matches(
    name: str,
    patterns: tuple[tuple[str, Any], ...] | None,
    *,
    deadline: float | None,
) -> bool:
    if patterns is None:
        return True
    for kind, pattern in patterns:
        if deadline is not None and time.monotonic() >= deadline:
            raise EngineError(
                "OPERATION_TIMEOUT",
                "Tensor-name filtering exceeded the operation deadline.",
            )
        if kind == "regex":
            timeout = REGEX_SEARCH_TIMEOUT_SECONDS
            if deadline is not None:
                timeout = min(timeout, max(0.0, deadline - time.monotonic()))
            try:
                if pattern.search(name, timeout=timeout) is not None:
                    return True
            except TimeoutError as exc:
                raise EngineError(
                    "OPERATION_TIMEOUT",
                    "A tensor-name regular expression exceeded its time limit.",
                    {"regexSearchTimeoutMs": int(REGEX_SEARCH_TIMEOUT_SECONDS * 1000)},
                ) from exc
        elif fnmatch.fnmatchcase(name, pattern):
            return True
    return False


def _component_selected(component: str, selected: frozenset[str] | None) -> bool:
    if selected is None:
        return True
    for item in selected:
        if item == component or component in COMPONENT_GROUPS.get(item, ()):
            return True
    return False


def _selected_name(
    name: str,
    checkpoints: tuple[TensorCheckpoint, ...],
    layers: frozenset[int] | None,
    components: frozenset[str] | None,
    patterns: tuple[tuple[str, Any], ...] | None,
    *,
    deadline: float | None,
) -> bool:
    if deadline is not None and time.monotonic() >= deadline:
        raise EngineError(
            "OPERATION_TIMEOUT",
            "Tensor-name filtering exceeded the operation deadline.",
        )
    if not _name_matches(name, patterns, deadline=deadline):
        return False
    layer, component = infer_canonical_component(name)
    if layers is not None and layer not in layers:
        return False
    if not _component_selected(component, components):
        return False
    return any(name in checkpoint.tensors for checkpoint in checkpoints)


def _status_for_shapes(
    name: str,
    shapes: tuple[tuple[int, ...], ...],
) -> tuple[str, tuple[int, ...] | None]:
    if all(shape == shapes[0] for shape in shapes[1:]):
        return "matched", shapes[0]
    _, component = infer_canonical_component(name)
    if (
        component not in {"embed", "lm_head"}
        or not shapes
        or any(len(shape) == 0 for shape in shapes)
    ):
        return "shapeMismatch", None
    if any(shape[1:] != shapes[0][1:] for shape in shapes[1:]):
        return "shapeMismatch", None
    minimum_rows = min(shape[0] for shape in shapes)
    if minimum_rows <= 0:
        return "shapeMismatch", None
    return "vocabResized", (minimum_rows, *shapes[0][1:])


def _dtype_tau(dtypes: Iterable[str], override: float | None) -> float:
    if override is not None:
        return override
    floors = [
        DEFAULT_NOISE_FLOORS[dtype] for dtype in dtypes if dtype in DEFAULT_NOISE_FLOORS
    ]
    return max(floors, default=DEFAULT_NOISE_FLOORS["F32"])


def _noise_policy(tau: float, override: float | None) -> dict[str, Any]:
    policy: dict[str, Any] = {
        "tau": tau,
        "selectionRule": "maxComparedDtypeDefault",
        "perDtypeDefaults": dict(DEFAULT_NOISE_FLOORS),
        "description": "Absolute elementwise weight-difference threshold. Per-tensor tau is the maximum default among compared supported dtypes; the report tau is the maximum listed default unless explicitly overridden.",
    }
    if override is not None:
        policy["override"] = override
    return policy


def _decode(
    checkpoint: TensorCheckpoint, tensor: TensorDescriptor, start: int, count: int
):
    raw = checkpoint.read_elements(tensor.name, start, count)
    values = decode_tensor_chunk(raw, tensor.dtype)
    if len(values) != count:
        raise EngineError(
            "TENSOR_INVALID",
            "Decoded tensor chunk length does not match its Safetensors header.",
            {"tensor": tensor.name},
        )
    return values


class _DiffAccumulator:
    def __init__(self) -> None:
        self.base_sq = 0.0
        self.target_sq = 0.0
        self.delta_sq = 0.0
        self.dot = 0.0
        self.abs_sum = 0.0
        self.max_abs = 0.0
        self.changed = 0
        self.count = 0

    def add(self, base, target, tau: float) -> None:
        import numpy as np

        b = base.astype(np.float64, copy=False)
        t = target.astype(np.float64, copy=False)
        delta = t - b
        absolute = np.abs(delta)
        self.base_sq += float(np.dot(b, b))
        self.target_sq += float(np.dot(t, t))
        self.delta_sq += float(np.dot(delta, delta))
        self.dot += float(np.dot(b, t))
        self.abs_sum += float(np.sum(absolute, dtype=np.float64))
        if absolute.size:
            self.max_abs = max(self.max_abs, float(np.max(absolute)))
        self.changed += int(np.count_nonzero(absolute > tau))
        self.count += int(absolute.size)

    def combine(self, other: _DiffAccumulator) -> None:
        self.base_sq += other.base_sq
        self.target_sq += other.target_sq
        self.delta_sq += other.delta_sq
        self.dot += other.dot
        self.abs_sum += other.abs_sum
        self.max_abs = max(self.max_abs, other.max_abs)
        self.changed += other.changed
        self.count += other.count

    def metrics(self) -> dict[str, float | None]:
        base_l2 = math.sqrt(self.base_sq)
        target_l2 = math.sqrt(self.target_sq)
        delta_l2 = math.sqrt(self.delta_sq)
        cosine = (
            self.dot / (base_l2 * target_l2) if base_l2 > 0 and target_l2 > 0 else None
        )
        if cosine is not None:
            cosine = max(-1.0, min(1.0, cosine))
        return {
            "baseL2": base_l2,
            "targetL2": target_l2,
            "deltaL2": delta_l2,
            "relativeL2Delta": delta_l2 / max(base_l2, _EPSILON),
            "cosineSimilarity": cosine,
            "maxAbsDelta": self.max_abs,
            "meanAbsDelta": self.abs_sum / self.count if self.count else 0.0,
            "changedFraction": self.changed / self.count if self.count else 0.0,
        }


class _HeadSelector:
    def __init__(
        self,
        layer: int,
        component: str,
        head_index: int,
        axis: int,
        start: int,
        end: int,
    ) -> None:
        self.layer = layer
        self.component = component
        self.head_index = head_index
        self.axis = axis
        self.start = start
        self.end = end
        self.accumulator = _DiffAccumulator()

    def mask(self, flat_indices, shape: tuple[int, ...]):
        if self.axis == 0:
            coordinate = flat_indices // math.prod(shape[1:])
        else:
            coordinate = flat_indices % shape[self.axis]
        return (coordinate >= self.start) & (coordinate < self.end)


def _metric_stream_diff(
    base: TensorCheckpoint,
    target: TensorCheckpoint,
    name: str,
    common_shape: tuple[int, ...],
    tau: float,
    limits: AnalysisLimits,
    head_selectors: list[_HeadSelector] | None = None,
) -> tuple[_DiffAccumulator | None, bool, int]:
    import numpy as np

    first = base.tensors[name]
    second = target.tensors[name]
    if (
        first.dtype not in SUPPORTED_FLOAT_DTYPES
        or second.dtype not in SUPPORTED_FLOAT_DTYPES
    ):
        return None, False, 0
    count = math.prod(common_shape)
    chunk = max(1, limits.max_decoded_bytes // _CHUNK_ACCOUNTING_BYTES_PER_ELEMENT)
    accumulator = _DiffAccumulator()
    peak = 0
    selectors = head_selectors or []
    for start in range(0, count, chunk):
        amount = min(chunk, count - start)
        left = _decode(base, first, start, amount)
        right = _decode(target, second, start, amount)
        peak = max(peak, amount * _CHUNK_ACCOUNTING_BYTES_PER_ELEMENT)
        if not bool(np.all(np.isfinite(left))) or not bool(np.all(np.isfinite(right))):
            return None, True, peak
        accumulator.add(left, right, tau)
        if selectors:
            flat_indices = np.arange(start, start + amount, dtype=np.int64)
            for selector in selectors:
                mask = selector.mask(flat_indices, common_shape)
                if bool(np.any(mask)):
                    selector.accumulator.add(left[mask], right[mask], tau)
    return accumulator, False, peak


def _source_dtype(
    checkpoints: tuple[TensorCheckpoint, ...], name: str
) -> tuple[str, ...]:
    return tuple(
        checkpoint.tensors[name].dtype
        for checkpoint in checkpoints
        if name in checkpoint.tensors
    )


def _summary_row_counts(
    statuses: Iterable[str], matched_elements: int
) -> dict[str, int]:
    values = tuple(statuses)
    return {
        "selectedTensorCount": len(values),
        "matchedTensorCount": sum(status == "matched" for status in values),
        "vocabResizedTensorCount": sum(status == "vocabResized" for status in values),
        "shapeMismatchTensorCount": sum(status == "shapeMismatch" for status in values),
        "missingInBaseCount": sum(status == "missingInBase" for status in values),
        "missingInTargetCount": sum(status == "missingInTarget" for status in values),
        "missingInModelACount": 0,
        "missingInModelBCount": 0,
        "skippedUnsupportedDtypeCount": sum(
            status == "skippedUnsupportedDtype" for status in values
        ),
        "skippedNonFiniteValuesCount": sum(
            status == "skippedNonFiniteValues" for status in values
        ),
        "matchedElementCount": matched_elements,
    }


def _new_warning(
    code: str,
    message: str,
    *,
    tensor_name: str | None = None,
    source: str | None = None,
) -> dict[str, str]:
    warning = {"code": code, "message": message}
    if tensor_name is not None:
        warning["tensorName"] = tensor_name
    if source is not None:
        warning["source"] = source
    return warning


def _rollups(
    rows: list[dict[str, Any]], aggregates: dict[str, _DiffAccumulator], tau: float
):
    layer_tensors: dict[int, int] = defaultdict(int)
    component_tensors: dict[tuple[int | None, str], int] = defaultdict(int)
    layer_aggs: dict[int, _DiffAccumulator] = defaultdict(_DiffAccumulator)
    component_aggs: dict[tuple[int | None, str], _DiffAccumulator] = defaultdict(
        _DiffAccumulator
    )
    for row in rows:
        layer, component = row.get("layerIndex"), row.get("component", "other")
        if layer is not None:
            layer_tensors[layer] += 1
        component_tensors[(layer, component)] += 1
        accumulator = aggregates.get(row["name"])
        if accumulator is not None:
            if layer is not None:
                layer_aggs[layer].combine(accumulator)
            component_aggs[(layer, component)].combine(accumulator)
    layer_rollups = [
        {
            "layerIndex": layer,
            "tensorCount": tensor_count,
            "matchedElementCount": layer_aggs[layer].count,
            "metrics": layer_aggs[layer].metrics(),
        }
        for layer, tensor_count in sorted(layer_tensors.items())
        if layer_aggs[layer].count
    ]
    component_rollups = [
        {
            "layerIndex": layer,
            "component": component,
            "tensorCount": tensor_count,
            "matchedElementCount": component_aggs[(layer, component)].count,
            "metrics": component_aggs[(layer, component)].metrics(),
        }
        for (layer, component), tensor_count in sorted(
            component_tensors.items(),
            key=lambda item: (-1 if item[0][0] is None else item[0][0], item[0][1]),
        )
        if component_aggs[(layer, component)].count
    ]
    return layer_rollups, component_rollups


def _effective_taus(
    checkpoints: tuple[TensorCheckpoint, ...],
    names: Iterable[str],
    override: float | None,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in names:
        result[name] = _dtype_tau(_source_dtype(checkpoints, name), override)
    return result


def _validate_inputs(
    layers: Iterable[int] | None,
    components: Iterable[str] | None,
    tensor_patterns: Iterable[str] | None,
    include_heads: bool,
    noise_floor: float | None,
    max_remote_bytes: int | None,
    limits: dict[str, Any] | None,
) -> tuple[
    frozenset[int] | None,
    frozenset[str] | None,
    tuple[tuple[str, Any], ...] | None,
    AnalysisLimits,
]:
    if type(include_heads) is not bool:
        raise EngineError("INVALID_REQUEST", "include_heads must be a boolean.")
    if noise_floor is not None and (
        isinstance(noise_floor, bool)
        or not isinstance(noise_floor, (int, float))
        or not math.isfinite(float(noise_floor))
        or noise_floor <= 0
    ):
        raise EngineError(
            "INVALID_REQUEST", "noise_floor must be a finite positive number."
        )
    checked_limits = analysis_limits(limits, max_remote_bytes)
    if checked_limits.max_decoded_bytes < _CHUNK_ACCOUNTING_BYTES_PER_ELEMENT:
        raise EngineError(
            "INVALID_REQUEST",
            f"maxDecodedBytes must be at least {_CHUNK_ACCOUNTING_BYTES_PER_ELEMENT} bytes for bounded numeric work.",
        )
    return (
        _valid_layer_filter(layers),
        _valid_component_filter(components),
        _compile_patterns(tensor_patterns),
        checked_limits,
    )


def _commit_id() -> str:
    for key in ("ALTER_COMMIT", "ALTER_SOURCE_COMMIT", "GIT_COMMIT"):
        value = os.environ.get(key)
        if value and re.fullmatch(r"[0-9a-fA-F]{7,64}", value):
            return value.lower()
    return "unknown"


def _created_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def compare_checkpoints(
    base: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    layers: Iterable[int] | None = None,
    components: Iterable[str] | None = None,
    tensor_patterns: Iterable[str] | None = None,
    include_heads: bool = False,
    max_remote_bytes: int | None = None,
    noise_floor: float | None = None,
    limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare matching tensor names in two local or explicitly named remote checkpoints.

    Filtering happens after bounded header reads and before any tensor payload
    range is read. Local files are read in small chunks; HTTP uses strict byte
    ranges and a single network-byte budget across both sources.
    """
    checked_layers, checked_components, patterns, checked_limits = _validate_inputs(
        layers,
        components,
        tensor_patterns,
        include_heads,
        noise_floor,
        max_remote_bytes,
        limits,
    )
    checkpoints = open_sources(
        (base, target), checked_limits, need_config=include_heads
    )
    base_source, target_source = checkpoints
    head_dimensions, head_layout_warning = (
        _equivalent_head_dimensions(checkpoints) if include_heads else (None, None)
    )
    names = sorted(
        name
        for name in base_source.tensors.keys() | target_source.tensors.keys()
        if _selected_name(
            name,
            checkpoints,
            checked_layers,
            checked_components,
            patterns,
            deadline=base_source.deadline,
        )
    )
    taus = _effective_taus(
        checkpoints, names, float(noise_floor) if noise_floor is not None else None
    )
    policy_tau = (
        float(noise_floor)
        if noise_floor is not None
        else max(DEFAULT_NOISE_FLOORS.values())
    )
    rows: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    accumulators: dict[str, _DiffAccumulator] = {}
    selectors_by_name: dict[str, list[_HeadSelector]] = {}
    head_slice_count = 0
    peak_decoded = 0
    matched_elements = 0
    statuses: list[str] = []
    for name in names:
        layer, component = infer_canonical_component(name)
        left = base_source.tensors.get(name)
        right = target_source.tensors.get(name)
        tau = taus[name]
        row: dict[str, Any] = {
            "name": name,
            "layerIndex": layer,
            "component": component,
            "noiseFloorUsed": tau,
        }
        if left is not None:
            row.update({"baseShape": list(left.shape), "baseDtype": left.dtype})
        if right is not None:
            row.update({"targetShape": list(right.shape), "targetDtype": right.dtype})
        if left is None:
            row["status"] = "missingInBase"
        elif right is None:
            row["status"] = "missingInTarget"
        else:
            status, common_shape = _status_for_shapes(name, (left.shape, right.shape))
            row["status"] = status
            if status == "vocabResized" and common_shape is not None:
                minimum_rows = common_shape[0]
                row["addedRowsBase"] = left.shape[0] - minimum_rows
                row["addedRowsTarget"] = right.shape[0] - minimum_rows
            if status in {"matched", "vocabResized"} and common_shape is not None:
                if any(
                    tensor.byte_length > checked_limits.max_tensor_bytes
                    for tensor in (left, right)
                ):
                    raise EngineError(
                        "MODEL_TOO_LARGE",
                        "Selected tensor exceeds the configured per-tensor byte limit.",
                        {
                            "tensor": name,
                            "maxTensorBytes": checked_limits.max_tensor_bytes,
                        },
                    )
                if (
                    left.dtype not in SUPPORTED_FLOAT_DTYPES
                    or right.dtype not in SUPPORTED_FLOAT_DTYPES
                ):
                    row["status"] = "skippedUnsupportedDtype"
                    warnings.append(
                        _new_warning(
                            "unsupported_dtype",
                            "Weight metric math supports F32, F16, and BF16 only; this tensor pair was skipped.",
                            tensor_name=name,
                        )
                    )
                else:
                    selectors = (
                        _build_head_selectors(
                            name,
                            common_shape,
                            head_dimensions,
                            remaining_slices=MAX_HEAD_SLICES - head_slice_count,
                        )
                        if head_dimensions is not None
                        else []
                    )
                    if selectors:
                        head_slice_count += len(selectors)
                        selectors_by_name[name] = selectors
                    accumulator, nonfinite, peak = _metric_stream_diff(
                        base_source,
                        target_source,
                        name,
                        common_shape,
                        tau,
                        checked_limits,
                        selectors,
                    )
                    peak_decoded = max(peak_decoded, peak)
                    if nonfinite:
                        row["status"] = "skippedNonFiniteValues"
                        head_slice_count -= len(selectors)
                        selectors_by_name.pop(name, None)
                        warnings.append(
                            _new_warning(
                                "non_finite_values",
                                "The tensor contains NaN or infinity; metric math was skipped to keep JSON finite.",
                                tensor_name=name,
                            )
                        )
                    elif accumulator is not None:
                        metrics = accumulator.metrics()
                        row["metrics"] = metrics
                        accumulators[name] = accumulator
                        matched_elements += accumulator.count
                        if metrics["cosineSimilarity"] is None:
                            warnings.append(
                                _new_warning(
                                    "undefined_cosine",
                                    "Cosine similarity is undefined because a tensor norm is zero.",
                                    tensor_name=name,
                                )
                            )
            elif status == "shapeMismatch":
                warnings.append(
                    _new_warning(
                        "shape_mismatch",
                        "Tensor shapes differ outside a recognized embedding or output-head vocabulary resize; metrics were skipped.",
                        tensor_name=name,
                    )
                )
        statuses.append(row["status"])
        rows.append(row)
    if not names:
        warnings.append(
            _new_warning("empty_selection", "The filters selected no tensor names.")
        )
    layer_rollups, component_rollups = _rollups(rows, accumulators, policy_tau)
    recommendations = []
    if (
        rows
        and sum(row.get("status") in {"matched", "vocabResized"} for row in rows) == 0
    ):
        advisory_summary = "No compatible floating-point tensor pairs were available for a weight-geometry advisory."
    else:
        near_identical = [
            row
            for row in rows
            if row.get("metrics") and row["metrics"]["changedFraction"] < 0.01
        ]
        for row in near_identical[:64]:
            recommendations.append(
                {
                    "kind": "nearIdentical",
                    "tensorName": row["name"],
                    "explanation": "More than 99% of compared elements are at or below the declared noise floor; this is a weight-geometry observation, not behavioral evidence.",
                }
            )
        advisory_summary = "Weight-difference geometry only; it does not establish a useful or behaviorally correct merge."
    report = {
        "schemaVersion": SCHEMA_VERSION,
        "operation": OPERATION,
        "createdUtc": _created_utc(),
        "alterCommit": _commit_id(),
        "sources": {
            "base": base_source.source_report,
            "target": target_source.source_report,
        },
        "noiseFloorPolicy": _noise_policy(
            policy_tau, float(noise_floor) if noise_floor is not None else None
        ),
        "limitsApplied": checked_limits.to_dict(
            bytes_read=sum(source.actual_bytes_read() for source in checkpoints),
            peak_decoded_bytes=peak_decoded,
            selected_tensor_count=len(rows),
        ),
        "summary": _summary_row_counts(statuses, matched_elements),
        "layerRollups": layer_rollups,
        "componentRollups": component_rollups,
        "tensors": rows,
        "warnings": warnings,
        "mergeAdvisory": {
            "basis": "weight-geometry-heuristic",
            "summary": advisory_summary,
            "recommendations": recommendations,
        },
    }
    if include_heads:
        if head_layout_warning is not None:
            head_slices, head_warnings = [], [head_layout_warning]
        else:
            head_slices, head_warnings = _collect_diff_head_slices(selectors_by_name)
        report["headSlices"] = head_slices
        report["warnings"].extend(head_warnings)
        report["limitsApplied"]["bytesRead"] = sum(
            source.actual_bytes_read() for source in checkpoints
        )
    return report


def _config_heads(config: dict[str, Any]) -> tuple[int, int, int] | None:
    def positive(names: tuple[str, ...]) -> int | None:
        for name in names:
            value = config.get(name)
            if type(value) is int and value > 0:
                return value
        return None

    query_heads = positive(("num_attention_heads", "n_head", "num_heads"))
    kv_heads = (
        positive(("num_key_value_heads", "num_kv_heads", "n_head_kv")) or query_heads
    )
    head_dim = positive(("head_dim", "kv_channels"))
    hidden_size = positive(("hidden_size", "n_embd", "d_model"))
    if (
        head_dim is None
        and hidden_size
        and query_heads
        and hidden_size % query_heads == 0
    ):
        head_dim = hidden_size // query_heads
    if (
        (query_heads is not None and query_heads > MAX_HEADS_PER_CONFIG)
        or (kv_heads is not None and kv_heads > MAX_HEADS_PER_CONFIG)
        or (head_dim is not None and head_dim > MAX_HEAD_DIM)
    ):
        raise EngineError(
            "MODEL_TOO_LARGE",
            "Model attention metadata exceeds the bounded head-slice limits.",
            {
                "maxConfigHeads": MAX_HEADS_PER_CONFIG,
                "maxHeadDim": MAX_HEAD_DIM,
                "queryHeads": query_heads,
                "keyValueHeads": kv_heads,
                "headDim": head_dim,
            },
        )
    if (
        query_heads is None
        or kv_heads is None
        or head_dim is None
        or query_heads % kv_heads != 0
    ):
        return None
    return query_heads, kv_heads, head_dim


def _equivalent_head_dimensions(
    checkpoints: tuple[TensorCheckpoint, ...],
) -> tuple[tuple[int, int, int] | None, dict[str, str] | None]:
    """Require every compared source to describe the same head layout."""
    layouts = tuple(_config_heads(source.config) for source in checkpoints)
    if any(layout is None for layout in layouts):
        return None, _new_warning(
            "head_layout_unavailable",
            "Head slices were skipped because every compared source must provide valid query-head, key/value-head, and head-dimension values in config.json.",
        )
    first = layouts[0]
    if any(layout != first for layout in layouts[1:]):
        displayed = ", ".join(
            f"source {index}: {layout}" for index, layout in enumerate(layouts, start=1)
        )
        return None, _new_warning(
            "head_layout_mismatch",
            "Head slices were skipped because compared source attention layouts differ; expected equivalent (query_heads, key_value_heads, head_dim) tuples. "
            + displayed,
        )
    return first, None


def _build_head_selectors(
    name: str,
    shape: tuple[int, ...],
    dimensions: tuple[int, int, int] | None,
    *,
    remaining_slices: int = MAX_HEAD_SLICES,
) -> list[_HeadSelector]:
    layer, canonical = infer_canonical_component(name)
    if layer is None or dimensions is None or len(shape) != 2:
        return []
    query_heads, kv_heads, head_dim = dimensions
    lower = name.lower()
    selectors: list[_HeadSelector] = []

    def ensure_slice_budget(count: int) -> None:
        if count > MAX_HEAD_SLICES_PER_TENSOR:
            raise EngineError(
                "MODEL_TOO_LARGE",
                "A selected tensor exceeds the per-tensor head-slice limit.",
                {
                    "tensor": name,
                    "requestedHeadSlices": count,
                    "maxHeadSlicesPerTensor": MAX_HEAD_SLICES_PER_TENSOR,
                },
            )
        if count > remaining_slices:
            raise EngineError(
                "MODEL_TOO_LARGE",
                "Selected tensors exceed the total head-slice limit.",
                {
                    "tensor": name,
                    "requestedHeadSlices": count,
                    "maxHeadSlices": MAX_HEAD_SLICES,
                },
            )

    if canonical == "attn_qkv":
        interleaved_neox = (
            "query_key_value" in lower or "gpt_neox" in lower or "gptneox" in lower
        )
        parts = (("attn_q", query_heads), ("attn_k", kv_heads), ("attn_v", kv_heads))
        total_heads = query_heads + 2 * kv_heads
        if interleaved_neox and shape[0] == total_heads * head_dim:
            ensure_slice_budget(total_heads)
            for head in range(query_heads):
                selectors.append(
                    _HeadSelector(
                        layer,
                        "attn_q",
                        head,
                        0,
                        3 * head * head_dim,
                        (3 * head + 1) * head_dim,
                    )
                )
            for head in range(kv_heads):
                selectors.append(
                    _HeadSelector(
                        layer,
                        "attn_k",
                        head,
                        0,
                        (3 * head + 1) * head_dim,
                        (3 * head + 2) * head_dim,
                    )
                )
                selectors.append(
                    _HeadSelector(
                        layer,
                        "attn_v",
                        head,
                        0,
                        (3 * head + 2) * head_dim,
                        (3 * head + 3) * head_dim,
                    )
                )
            return selectors
        if shape[0] == total_heads * head_dim:
            axis = 0
        elif shape[1] == total_heads * head_dim:
            axis = 1
        else:
            return []
        ensure_slice_budget(total_heads)
        offset = 0
        for component, count in parts:
            for head in range(count):
                start = offset + head * head_dim
                selectors.append(
                    _HeadSelector(layer, component, head, axis, start, start + head_dim)
                )
            offset += count * head_dim
        return selectors
    if canonical in {"attn_q", "attn_k", "attn_v"}:
        head_count = kv_heads if canonical in {"attn_k", "attn_v"} else query_heads
        expected = head_count * head_dim
        axis = 0 if shape[0] == expected else 1 if shape[1] == expected else None
        if axis is None:
            return []
        ensure_slice_budget(head_count)
        # Hugging Face query/key/value projection weights are [out, in], so
        # their head blocks occupy the first axis even for square matrices.
        if any(
            token in lower
            for token in ("q_proj", "k_proj", "v_proj", "query", "key", "value")
        ):
            axis = 0
        return [
            _HeadSelector(
                layer, canonical, head, axis, head * head_dim, (head + 1) * head_dim
            )
            for head in range(head_count)
        ]
    if canonical == "attn_o" and shape[1] == query_heads * head_dim:
        ensure_slice_budget(query_heads)
        return [
            _HeadSelector(
                layer, "attn_o", head, 1, head * head_dim, (head + 1) * head_dim
            )
            for head in range(query_heads)
        ]
    return []


def _collect_diff_head_slices(selectors_by_name: dict[str, list[_HeadSelector]]):
    rows: list[dict[str, Any]] = []
    for tensor_name, selectors in selectors_by_name.items():
        for selector in selectors:
            accumulator = selector.accumulator
            if accumulator.count:
                rows.append(
                    {
                        "layerIndex": selector.layer,
                        "component": selector.component,
                        "headIndex": selector.head_index,
                        "tensorName": tensor_name,
                        "metrics": accumulator.metrics(),
                    }
                )
    warnings: list[dict[str, str]] = []
    if not rows:
        warnings.append(
            _new_warning(
                "head_slices_unavailable",
                "No selected tensor had a supported Q/K/V/O layout with complete attention dimensions in config.json.",
            )
        )
    return rows, warnings
