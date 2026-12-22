from __future__ import annotations

import pytest
from alter_engine.research_stats import (
    bootstrap_mean_difference,
    holm_bonferroni,
    max_statistic_permutation_test,
    template_breakdown,
)


def test_bootstrap_mean_difference_constant_groups_has_hand_computed_interval() -> None:
    result = bootstrap_mean_difference(
        [4.0, 4.0],
        [1.0, 1.0],
        resamples=20,
        seed=17,
    )

    assert result["difference"] == 3.0
    assert result["lower"] == 3.0
    assert result["upper"] == 3.0
    assert result["resamples"] == 20


def test_bootstrap_mean_difference_is_reproducible_for_a_seed() -> None:
    args = (
        [0.0, 1.0, 3.0],
        [1.0, 2.0],
    )
    first = bootstrap_mean_difference(*args, resamples=500, seed=4)
    second = bootstrap_mean_difference(*args, resamples=500, seed=4)
    assert first == second


def test_bootstrap_requires_configured_minimum_prompt_count() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        bootstrap_mean_difference(
            [1.0, 2.0],
            [0.0, 1.0, 2.0],
            resamples=10,
            min_group_size=3,
        )


def test_template_breakdown_returns_hand_computed_per_template_means() -> None:
    observations = [
        {"head": 10, "template": "library", "effect": 1.0},
        {"head": 10, "template": "library", "effect": 3.0},
        {"head": 10, "template": "exchange", "effect": -1.0},
        {"head": 9, "template": "library", "effect": 999.0},
    ]

    assert template_breakdown(observations, 10) == {
        "exchange": {"count": 1, "mean": -1.0},
        "library": {"count": 2, "mean": 2.0},
    }


def test_holm_bonferroni_returns_monotone_hand_computed_adjustments() -> None:
    p_values = [0.005, 0.01, 0.02, 0.025, 0.04, 0.05, 0.08, 0.1, 0.2, 0.3, 0.8, 1.0]

    assert holm_bonferroni(p_values) == pytest.approx(
        [0.06, 0.11, 0.2, 0.225, 0.32, 0.35, 0.48, 0.5, 0.8, 0.9, 1.0, 1.0]
    )


def test_holm_bonferroni_restores_adjusted_values_to_original_order() -> None:
    p_values = [0.4, 0.01, 0.8, 0.2, 0.05, 0.03, 0.6, 0.7, 0.9, 0.12, 0.15, 0.25]
    adjusted = holm_bonferroni(p_values)
    assert len(adjusted) == 12
    assert all(adjusted[index] >= p_values[index] for index in range(12))
    assert all(0 <= value <= 1 for value in adjusted)


def _permutation_inputs() -> tuple[dict[int, list[float]], list[str], list[str]]:
    labels = ["task", "control", "task", "control"]
    blocks = ["pair-a", "pair-a", "pair-b", "pair-b"]
    effects = {head: [1.0, 0.0, 1.0, 0.0] for head in range(12)}
    return effects, labels, blocks


def test_max_statistic_permutation_reports_selected_head_against_family_null() -> None:
    effects, labels, blocks = _permutation_inputs()
    result = max_statistic_permutation_test(
        effects,
        labels,
        blocks,
        group_a="task",
        group_b="control",
        resamples=100,
        seed=17,
    )

    assert result["head_count"] == 12
    assert result["top_head"] == 0
    assert result["top_head_difference"] == 1.0
    assert len(result["null_max_statistics"]) == 100
    assert 0 < result["p_value"] <= 1


def test_max_statistic_permutation_is_reproducible_for_a_seed() -> None:
    args = _permutation_inputs()
    first = max_statistic_permutation_test(
        *args,
        group_a="task",
        group_b="control",
        resamples=50,
        seed=123,
    )
    second = max_statistic_permutation_test(
        *args,
        group_a="task",
        group_b="control",
        resamples=50,
        seed=123,
    )
    assert first == second


def test_max_statistic_permutation_rejects_mismatched_prompt_lengths() -> None:
    effects, labels, blocks = _permutation_inputs()
    effects[0] = [1.0, 0.0]
    with pytest.raises(ValueError, match="match the group_labels length"):
        max_statistic_permutation_test(
            effects,
            labels,
            blocks,
            group_a="task",
            group_b="control",
            resamples=5,
        )


def test_max_statistic_permutation_requires_both_labels_in_each_block() -> None:
    effects, labels, blocks = _permutation_inputs()
    blocks[-1] = "pair-a"
    with pytest.raises(ValueError, match="both groups"):
        max_statistic_permutation_test(
            effects,
            labels,
            blocks,
            group_a="task",
            group_b="control",
            resamples=5,
        )


def test_holm_bonferroni_rejects_wrong_family_size_and_invalid_values() -> None:
    with pytest.raises(ValueError, match="exactly 12"):
        holm_bonferroni([0.01, 0.02])
    with pytest.raises(ValueError, match="between 0 and 1"):
        holm_bonferroni([0.01] * 11 + [1.1])
