"""Three-way CPU-streaming weight geometry diagnostics.

Conflict labels are deterministic weight-geometry heuristics. They do not
predict merge quality, causal behavior, or model performance.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from ._weight_sources import AnalysisLimits, TensorCheckpoint, open_sources
from .errors import EngineError
from .weight_diff import (
    _CHUNK_ACCOUNTING_BYTES_PER_ELEMENT,
    DEFAULT_NOISE_FLOORS,
    MAX_HEAD_SLICES,
    SCHEMA_VERSION,
    _build_head_selectors,
    _commit_id,
    _created_utc,
    _decode,
    _dtype_tau,
    _equivalent_head_dimensions,
    _new_warning,
    _selected_name,
    _status_for_shapes,
    _summary_row_counts,
    _validate_inputs,
    infer_canonical_component,
)

_EPSILON = 1e-12


class _RadarAccumulator:
    def __init__(self) -> None:
        self.base_sq = 0.0
        self.delta_a_sq = 0.0
        self.delta_b_sq = 0.0
        self.delta_dot = 0.0
        self.total = 0
        self.active_a = 0
        self.active_b = 0
        self.joint = 0
        self.conflicts = 0

    def add(self, base, model_a, model_b, tau: float) -> None:
        import numpy as np

        b = base.astype(np.float64, copy=False)
        a = model_a.astype(np.float64, copy=False)
        c = model_b.astype(np.float64, copy=False)
        delta_a = a - b
        delta_b = c - b
        active_a = np.abs(delta_a) > tau
        active_b = np.abs(delta_b) > tau
        both = active_a & active_b
        self.base_sq += float(np.dot(b, b))
        self.delta_a_sq += float(np.dot(delta_a, delta_a))
        self.delta_b_sq += float(np.dot(delta_b, delta_b))
        self.delta_dot += float(np.dot(delta_a, delta_b))
        self.total += int(b.size)
        self.active_a += int(np.count_nonzero(active_a))
        self.active_b += int(np.count_nonzero(active_b))
        self.joint += int(np.count_nonzero(both))
        self.conflicts += int(
            np.count_nonzero(both & (np.signbit(delta_a) != np.signbit(delta_b)))
        )

    def combine(self, other: _RadarAccumulator) -> None:
        self.base_sq += other.base_sq
        self.delta_a_sq += other.delta_a_sq
        self.delta_b_sq += other.delta_b_sq
        self.delta_dot += other.delta_dot
        self.total += other.total
        self.active_a += other.active_a
        self.active_b += other.active_b
        self.joint += other.joint
        self.conflicts += other.conflicts

    def metrics(self) -> dict[str, float | str | None]:
        base_l2 = math.sqrt(self.base_sq)
        delta_a_l2 = math.sqrt(self.delta_a_sq)
        delta_b_l2 = math.sqrt(self.delta_b_sq)
        cosine = (
            self.delta_dot / (delta_a_l2 * delta_b_l2)
            if delta_a_l2 > 0 and delta_b_l2 > 0
            else None
        )
        if cosine is not None:
            cosine = max(-1.0, min(1.0, cosine))
        overlap = self.joint / self.total if self.total else 0.0
        sign_rate = self.conflicts / self.joint if self.joint else None
        if self.active_a == 0 and self.active_b == 0:
            classification = "dormant"
        elif self.active_a == 0 or self.active_b == 0:
            classification = "single_sided"
        elif (
            cosine is not None
            and sign_rate is not None
            and cosine <= -0.5
            and sign_rate >= 0.5
            and overlap >= 0.1
        ):
            classification = "high_conflict"
        elif cosine is not None and cosine >= 0.25:
            classification = "aligned"
        elif cosine is not None and abs(cosine) < 0.1:
            classification = "orthogonal"
        else:
            classification = "mild_conflict"
        return {
            "deltaAL2": delta_a_l2,
            "deltaBL2": delta_b_l2,
            "relativeDeltaA": delta_a_l2 / max(base_l2, _EPSILON),
            "relativeDeltaB": delta_b_l2 / max(base_l2, _EPSILON),
            "deltaCosineSimilarity": cosine,
            "signConflictRate": sign_rate,
            # Denominator is all compared elements, so sparse overlap remains
            # visible as a small fraction instead of looking deceptively high.
            "activeOverlapFraction": overlap,
            "magnitudeRatio": delta_a_l2 / max(delta_b_l2, _EPSILON),
            "classification": classification,
        }


def _metric_stream_radar(
    base: TensorCheckpoint,
    model_a: TensorCheckpoint,
    model_b: TensorCheckpoint,
    name: str,
    common_shape: tuple[int, ...],
    tau: float,
    limits: AnalysisLimits,
    head_selectors: list[Any] | None = None,
) -> tuple[_RadarAccumulator | None, bool, int]:
    import numpy as np

    tensors = (base.tensors[name], model_a.tensors[name], model_b.tensors[name])
    supported = {"F32", "F16", "BF16"}
    if any(tensor.dtype not in supported for tensor in tensors):
        return None, False, 0
    count = math.prod(common_shape)
    chunk = max(1, limits.max_decoded_bytes // _CHUNK_ACCOUNTING_BYTES_PER_ELEMENT)
    accumulator = _RadarAccumulator()
    peak = 0
    selectors = head_selectors or []
    for start in range(0, count, chunk):
        amount = min(chunk, count - start)
        b, a, c = (
            _decode(checkpoint, tensor, start, amount)
            for checkpoint, tensor in zip((base, model_a, model_b), tensors)
        )
        peak = max(peak, amount * _CHUNK_ACCOUNTING_BYTES_PER_ELEMENT)
        if (
            not bool(np.all(np.isfinite(b)))
            or not bool(np.all(np.isfinite(a)))
            or not bool(np.all(np.isfinite(c)))
        ):
            return None, True, peak
        accumulator.add(b, a, c, tau)
        if selectors:
            flat_indices = np.arange(start, start + amount, dtype=np.int64)
            for selector in selectors:
                mask = selector.mask(flat_indices, common_shape)
                if bool(np.any(mask)):
                    selector.accumulator.add(b[mask], a[mask], c[mask], tau)
    return accumulator, False, peak


def _radar_rollups(
    rows: list[dict[str, Any]], aggregates: dict[str, _RadarAccumulator]
):
    layer_counts: dict[int, int] = defaultdict(int)
    component_counts: dict[tuple[int | None, str], int] = defaultdict(int)
    layers: dict[int, _RadarAccumulator] = defaultdict(_RadarAccumulator)
    components: dict[tuple[int | None, str], _RadarAccumulator] = defaultdict(
        _RadarAccumulator
    )
    for row in rows:
        layer, component = row.get("layerIndex"), row.get("component", "other")
        if layer is not None:
            layer_counts[layer] += 1
        component_counts[(layer, component)] += 1
        aggregate = aggregates.get(row["name"])
        if aggregate is not None:
            if layer is not None:
                layers[layer].combine(aggregate)
            components[(layer, component)].combine(aggregate)
    layer_rollups = [
        {
            "layerIndex": layer,
            "tensorCount": count,
            "matchedElementCount": layers[layer].total,
            "metrics": layers[layer].metrics(),
        }
        for layer, count in sorted(layer_counts.items())
        if layers[layer].total
    ]
    component_rollups = [
        {
            "layerIndex": layer,
            "component": component,
            "tensorCount": count,
            "matchedElementCount": components[(layer, component)].total,
            "metrics": components[(layer, component)].metrics(),
        }
        for (layer, component), count in sorted(
            component_counts.items(),
            key=lambda item: (-1 if item[0][0] is None else item[0][0], item[0][1]),
        )
        if components[(layer, component)].total
    ]
    return layer_rollups, component_rollups


def radar_checkpoints(
    base: str | Any,
    model_a: str | Any,
    model_b: str | Any,
    *,
    layers: Iterable[int] | None = None,
    components: Iterable[str] | None = None,
    tensor_patterns: Iterable[str] | None = None,
    include_heads: bool = False,
    max_remote_bytes: int | None = None,
    noise_floor: float | None = None,
    limits: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two checkpoint deltas against a shared base, tensor by tensor."""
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
        (base, model_a, model_b), checked_limits, need_config=include_heads
    )
    base_source, model_a_source, model_b_source = checkpoints
    head_dimensions, head_layout_warning = (
        _equivalent_head_dimensions(checkpoints) if include_heads else (None, None)
    )
    names = sorted(
        name
        for name in base_source.tensors.keys()
        | model_a_source.tensors.keys()
        | model_b_source.tensors.keys()
        if _selected_name(
            name,
            checkpoints,
            checked_layers,
            checked_components,
            patterns,
            deadline=base_source.deadline,
        )
    )
    taus = {
        name: _dtype_tau(
            (
                checkpoint.tensors[name].dtype
                for checkpoint in checkpoints
                if name in checkpoint.tensors
            ),
            float(noise_floor) if noise_floor is not None else None,
        )
        for name in names
    }
    rows: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    accumulators: dict[str, _RadarAccumulator] = {}
    selectors_by_name: dict[str, list[Any]] = {}
    head_slice_count = 0
    peak_decoded = 0
    matched_elements = 0
    statuses: list[str] = []
    for name in names:
        layer, component = infer_canonical_component(name)
        tensors = tuple(checkpoint.tensors.get(name) for checkpoint in checkpoints)
        missing_sources = []
        if tensors[0] is None:
            missing_sources.append("base")
        if tensors[1] is None:
            missing_sources.append("modelA")
        if tensors[2] is None:
            missing_sources.append("modelB")
        row: dict[str, Any] = {
            "name": name,
            "layerIndex": layer,
            "component": component,
            "noiseFloorUsed": taus[name],
            "missingSources": missing_sources,
        }
        keys = ("baseShape", "modelAShape", "modelBShape")
        dtype_keys = ("baseDtype", "modelADtype", "modelBDtype")
        for tensor, shape_key, dtype_key in zip(tensors, keys, dtype_keys):
            if tensor is not None:
                row[shape_key] = list(tensor.shape)
                row[dtype_key] = tensor.dtype
        if tensors[0] is None:
            row["status"] = "missingInBase"
        elif tensors[1] is None and tensors[2] is None:
            row["status"] = "missingInBothCandidates"
        elif tensors[1] is None:
            row["status"] = "missingInModelA"
        elif tensors[2] is None:
            row["status"] = "missingInModelB"
        else:
            shape_status, common_shape = _status_for_shapes(
                name, tuple(tensor.shape for tensor in tensors if tensor is not None)
            )
            row["status"] = shape_status
            if shape_status == "vocabResized" and common_shape is not None:
                min_rows = common_shape[0]
                row["addedRowsBase"] = tensors[0].shape[0] - min_rows
                row["addedRowsModelA"] = tensors[1].shape[0] - min_rows
                row["addedRowsModelB"] = tensors[2].shape[0] - min_rows
            if shape_status in {"matched", "vocabResized"} and common_shape is not None:
                if any(
                    tensor.byte_length > checked_limits.max_tensor_bytes
                    for tensor in tensors
                    if tensor is not None
                ):
                    raise EngineError(
                        "MODEL_TOO_LARGE",
                        "Selected tensor exceeds the configured per-tensor byte limit.",
                        {
                            "tensor": name,
                            "maxTensorBytes": checked_limits.max_tensor_bytes,
                        },
                    )
                if any(
                    tensor.dtype not in {"F32", "F16", "BF16"}
                    for tensor in tensors
                    if tensor is not None
                ):
                    row["status"] = "skippedUnsupportedDtype"
                    warnings.append(
                        _new_warning(
                            "unsupported_dtype",
                            "Weight metric math supports F32, F16, and BF16 only; this tensor triple was skipped.",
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
                    for selector in selectors:
                        selector.accumulator = _RadarAccumulator()
                    if selectors:
                        head_slice_count += len(selectors)
                        selectors_by_name[name] = selectors
                    accumulator, nonfinite, peak = _metric_stream_radar(
                        base_source,
                        model_a_source,
                        model_b_source,
                        name,
                        common_shape,
                        taus[name],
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
                        matched_elements += accumulator.total
                        if metrics["deltaCosineSimilarity"] is None:
                            warnings.append(
                                _new_warning(
                                    "undefined_cosine",
                                    "Delta cosine similarity is undefined because one model delta has zero norm.",
                                    tensor_name=name,
                                )
                            )
                        if metrics["signConflictRate"] is None:
                            warnings.append(
                                _new_warning(
                                    "undefined_sign_conflict_rate",
                                    "Sign conflict rate is undefined because there are no jointly active elements above tau.",
                                    tensor_name=name,
                                )
                            )
            elif shape_status == "shapeMismatch":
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
    layer_rollups, component_rollups = _radar_rollups(rows, accumulators)
    summary = _summary_row_counts(statuses, matched_elements)
    missing_base = sum("base" in row["missingSources"] for row in rows)
    missing_a = sum("modelA" in row["missingSources"] for row in rows)
    missing_b = sum("modelB" in row["missingSources"] for row in rows)
    summary["missingInBaseCount"] = missing_base
    summary["missingInModelACount"] = missing_a
    summary["missingInModelBCount"] = missing_b
    recommendations: list[dict[str, Any]] = []
    for row in layer_rollups:
        metrics = row["metrics"]
        if metrics["classification"] == "high_conflict":
            recommendations.append(
                {
                    "kind": "highConflictLayer",
                    "layerIndex": row["layerIndex"],
                    "explanation": "Delta vectors meet the documented high-conflict heuristic; inspect this layer before considering a merge. The label is not merge-quality evidence.",
                }
            )
        ratio = metrics["magnitudeRatio"]
        if ratio >= 4.0 or ratio <= 0.25:
            recommendations.append(
                {
                    "kind": "magnitudeImbalance",
                    "layerIndex": row["layerIndex"],
                    "explanation": "The aggregate A/B delta L2 ratio is at least 4:1 or at most 1:4; per-layer scaling is a diagnostic candidate, not a recommendation to merge.",
                }
            )
    for row in rows:
        metrics = row.get("metrics")
        if metrics and metrics["classification"] == "dormant":
            recommendations.append(
                {
                    "kind": "nearIdentical",
                    "tensorName": row["name"],
                    "explanation": "Neither candidate delta contains an element above the declared noise floor; this is a weight-geometry observation only.",
                }
            )
    if accumulators:
        advisory_summary = "Layer conflict, magnitude imbalance, and near-identical flags are weight-geometry heuristics; no merged model was built or evaluated."
    else:
        advisory_summary = "No compatible floating-point tensor triples were available for a weight-geometry advisory."
    report: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "operation": "conflict-radar",
        "createdUtc": _created_utc(),
        "alterCommit": _commit_id(),
        "sources": {
            "base": base_source.source_report,
            "modelA": model_a_source.source_report,
            "modelB": model_b_source.source_report,
        },
        "noiseFloorPolicy": {
            "tau": float(noise_floor)
            if noise_floor is not None
            else max(DEFAULT_NOISE_FLOORS.values()),
            "selectionRule": "maxComparedDtypeDefault",
            "perDtypeDefaults": dict(DEFAULT_NOISE_FLOORS),
            "description": "Absolute elementwise weight-difference threshold. Per-tensor tau is the maximum default among compared supported dtypes; the report tau is the maximum listed default unless explicitly overridden.",
            **({"override": float(noise_floor)} if noise_floor is not None else {}),
        },
        "limitsApplied": checked_limits.to_dict(
            bytes_read=sum(source.actual_bytes_read() for source in checkpoints),
            peak_decoded_bytes=peak_decoded,
            selected_tensor_count=len(rows),
        ),
        "summary": summary,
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
            head_slices, head_warnings = _collect_radar_head_slices(selectors_by_name)
        report["headSlices"] = head_slices
        report["warnings"].extend(head_warnings)
        report["limitsApplied"]["bytesRead"] = sum(
            source.actual_bytes_read() for source in checkpoints
        )
    return report


def _collect_radar_head_slices(selectors_by_name: dict[str, list[Any]]):
    rows: list[dict[str, Any]] = []
    for tensor_name, selectors in selectors_by_name.items():
        for selector in selectors:
            accumulator = selector.accumulator
            if accumulator.total:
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
