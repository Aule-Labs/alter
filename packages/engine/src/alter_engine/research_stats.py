"""Small deterministic statistics helpers for research summaries.

These helpers consume supplied per-observation values. They do not load a
model, read a checkpoint, or reconstruct prompt-level values from aggregates.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

CANDIDATE_HEAD_COUNT = 12
MAX_RESAMPLES = 100_000


def _validate_resampling(resamples: int, seed: int) -> None:
    if type(resamples) is not int or not 1 <= resamples <= MAX_RESAMPLES:
        raise ValueError(f"resamples must be an integer between 1 and {MAX_RESAMPLES}.")
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")


def _finite_values(values: Sequence[float], name: str, minimum: int = 1) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of finite numbers.")
    if len(values) < minimum:
        raise ValueError(f"{name} must contain at least {minimum} value(s).")
    converted: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{index}] must be a finite number.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be a finite number.")
        converted.append(number)
    return converted


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    """Return the linearly interpolated percentile (Hyndman-Fan type 7)."""
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1.0 - fraction)
        + sorted_values[upper_index] * fraction
    )


def bootstrap_mean_difference(
    group_a: Sequence[float],
    group_b: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
    min_group_size: int = 2,
) -> dict[str, float | int]:
    """Bootstrap the independent-sample difference ``mean(A) - mean(B)``.

    Each group is resampled independently with replacement and at its original
    size. The interval is the percentile interval with linear interpolation.
    Use a paired method instead when observations are paired; this function
    deliberately does not infer pairing from equal sequence lengths.

    This is an IID per-observation bootstrap. It estimates uncertainty under
    that caller-supplied sampling assumption; it is not automatically a
    population interval for clustered, repeated, or convenience-sampled data.
    """
    _validate_resampling(resamples, seed)
    if type(min_group_size) is not int or min_group_size < 1:
        raise ValueError("min_group_size must be a positive integer.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError("confidence must be a number between 0 and 1.")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    values_a = _finite_values(group_a, "group_a", min_group_size)
    values_b = _finite_values(group_b, "group_b", min_group_size)
    rng = random.Random(seed)
    bootstrap_differences = sorted(
        fmean(rng.choices(values_a, k=len(values_a)))
        - fmean(rng.choices(values_b, k=len(values_b)))
        for _ in range(resamples)
    )
    tail = (1.0 - confidence) / 2.0
    return {
        "difference": fmean(values_a) - fmean(values_b),
        "lower": _percentile(bootstrap_differences, tail),
        "upper": _percentile(bootstrap_differences, 1.0 - tail),
        "confidence": confidence,
        "resamples": resamples,
        "seed": seed,
        "group_a_count": len(values_a),
        "group_b_count": len(values_b),
    }


def template_breakdown(
    observations: Sequence[Mapping[str, Any]],
    head_id: int,
) -> dict[str, dict[str, float | int]]:
    """Summarize per-prompt effects for one head, separated by template.

    Every row must contain ``head``, ``template``, and ``effect``. Template
    labels are non-empty strings so serialized output has stable keys.
    """
    if type(head_id) is not int or head_id < 0:
        raise ValueError("head_id must be a non-negative integer.")
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise TypeError("observations must be a sequence of records.")
    if not observations:
        raise ValueError("observations must be a non-empty sequence of records.")

    values_by_template: dict[str, list[float]] = defaultdict(list)
    for index, row in enumerate(observations):
        if not isinstance(row, Mapping):
            raise TypeError(f"observations[{index}] must be a mapping.")
        row_head = row.get("head")
        if type(row_head) is not int or row_head < 0:
            raise ValueError(
                f"observations[{index}].head must be a non-negative integer."
            )
        template = row.get("template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError(
                f"observations[{index}].template must be a non-empty string."
            )
        effect = _finite_values([row.get("effect")], f"observations[{index}].effect")[0]
        if row_head == head_id:
            values_by_template[template].append(effect)

    if not values_by_template:
        raise ValueError(f"No observations were provided for head {head_id}.")
    return {
        template: {"count": len(values), "mean": fmean(values)}
        for template, values in sorted(values_by_template.items())
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values for the 12 candidate heads."""
    values = _finite_values(p_values, "p_values", minimum=0)
    if len(values) != CANDIDATE_HEAD_COUNT:
        raise ValueError(
            f"p_values must contain exactly {CANDIDATE_HEAD_COUNT} values."
        )
    if any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("p_values must be between 0 and 1.")

    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    adjusted = [0.0] * len(values)
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (len(values) - rank) * values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def max_statistic_permutation_test(
    effects_by_head: Mapping[int, Sequence[float]],
    group_labels: Sequence[str],
    blocks: Sequence[str],
    *,
    group_a: str,
    group_b: str,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Test group mean differences with a max-|difference| permutation null.

    Group labels are permuted within each caller-supplied block, preserving the
    number of labels from each group in that block. Each permutation computes
    the absolute difference in means for all twelve heads and retains the
    largest value. ``p_value`` compares the observed selected top head to this
    family-wise null using the plus-one Monte Carlo correction.

    The caller must supply blocks where group labels are exchangeable under the
    null. This function cannot validate that scientific assumption.
    """
    _validate_resampling(resamples, seed)
    if (
        not isinstance(group_a, str)
        or not group_a
        or not isinstance(group_b, str)
        or not group_b
    ):
        raise ValueError("group_a and group_b must be non-empty strings.")
    if group_a == group_b:
        raise ValueError("group_a and group_b must be different.")
    if isinstance(group_labels, (str, bytes)) or not isinstance(group_labels, Sequence):
        raise TypeError("group_labels must be a sequence.")
    if isinstance(blocks, (str, bytes)) or not isinstance(blocks, Sequence):
        raise TypeError("blocks must be a sequence.")
    if len(group_labels) != len(blocks):
        raise ValueError("group_labels and blocks must have matching lengths.")
    if not group_labels:
        raise ValueError("at least one prompt is required.")
    if any(not isinstance(label, str) for label in group_labels):
        raise ValueError("every group label must be a string.")
    if any(not isinstance(block, str) or not block for block in blocks):
        raise ValueError("every block label must be a non-empty string.")
    if any(label not in {group_a, group_b} for label in group_labels):
        raise ValueError("group_labels may contain only group_a and group_b.")

    if len(effects_by_head) != CANDIDATE_HEAD_COUNT:
        raise ValueError(
            f"effects_by_head must contain exactly {CANDIDATE_HEAD_COUNT} heads."
        )
    normalized_effects: dict[int, list[float]] = {}
    for head_id, values in effects_by_head.items():
        if type(head_id) is not int or head_id < 0:
            raise ValueError("head identifiers must be non-negative integers.")
        normalized_effects[head_id] = _finite_values(
            values, f"effects_by_head[{head_id}]"
        )
        if len(normalized_effects[head_id]) != len(group_labels):
            raise ValueError("every head's effects must match the group_labels length.")
    head_ids = sorted(normalized_effects)
    if len(set(head_ids)) != CANDIDATE_HEAD_COUNT:
        raise ValueError("head identifiers must be unique.")

    indices_by_block: dict[str, list[int]] = defaultdict(list)
    for index, block in enumerate(blocks):
        indices_by_block[block].append(index)
    for block, indices in indices_by_block.items():
        labels_in_block = {group_labels[index] for index in indices}
        if labels_in_block != {group_a, group_b}:
            raise ValueError(
                f"block {block!r} must contain observations from both groups."
            )

    group_a_indices = [
        index for index, label in enumerate(group_labels) if label == group_a
    ]
    group_b_indices = [
        index for index, label in enumerate(group_labels) if label == group_b
    ]
    if not group_a_indices or not group_b_indices:
        raise ValueError("both groups must contain at least one prompt.")

    def mean_difference(
        values: Sequence[float], selected_a: Sequence[int], selected_b: Sequence[int]
    ) -> float:
        return fmean(values[index] for index in selected_a) - fmean(
            values[index] for index in selected_b
        )

    observed_differences = {
        head_id: mean_difference(
            normalized_effects[head_id], group_a_indices, group_b_indices
        )
        for head_id in head_ids
    }
    top_head = min(
        head_ids, key=lambda head_id: (-abs(observed_differences[head_id]), head_id)
    )
    observed_max = abs(observed_differences[top_head])

    rng = random.Random(seed)
    null_max_statistics: list[float] = []
    for _ in range(resamples):
        permuted_a: list[int] = []
        permuted_b: list[int] = []
        for indices in indices_by_block.values():
            count_a = sum(group_labels[index] == group_a for index in indices)
            selected_a = rng.sample(indices, count_a)
            selected_a_set = set(selected_a)
            permuted_a.extend(selected_a)
            permuted_b.extend(index for index in indices if index not in selected_a_set)
        null_max_statistics.append(
            max(
                abs(
                    mean_difference(normalized_effects[head_id], permuted_a, permuted_b)
                )
                for head_id in head_ids
            )
        )

    exceedances = sum(statistic >= observed_max for statistic in null_max_statistics)
    return {
        "group_a": group_a,
        "group_b": group_b,
        "head_count": CANDIDATE_HEAD_COUNT,
        "observed_differences": observed_differences,
        "top_head": top_head,
        "top_head_difference": observed_differences[top_head],
        "observed_max_statistic": observed_max,
        "null_max_statistics": null_max_statistics,
        "p_value": (exceedances + 1) / (resamples + 1),
        "resamples": resamples,
        "seed": seed,
        "permutation_unit": "group labels within each block",
    }
