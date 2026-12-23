from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest
from alter_engine.conflict_radar import radar_checkpoints
from jsonschema import Draft202012Validator


def _assert_report_matches_shared_schema(
    report: dict[str, Any], schema_name: str
) -> None:
    serialized = json.dumps(report, allow_nan=False)
    round_tripped = json.loads(serialized)
    assert round_tripped == report

    repository_root = Path(__file__).resolve().parents[2]
    schema_path = repository_root / "packages/shared/schemas" / schema_name
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(round_tripped),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    assert not errors, "\n".join(
        f"{list(error.absolute_path)}: {error.message}" for error in errors
    )


def _f32(*values: float) -> bytes:
    return struct.pack("<" + "f" * len(values), *values)


def _write_model(
    root: Path,
    tensors: list[tuple[str, list[int], bytes]],
    *,
    config: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            config
            or {
                "model_type": "gpt2",
                "n_layer": 1,
                "n_head": 2,
                "n_embd": 2,
                "vocab_size": 8,
            }
        ),
        encoding="utf-8",
    )
    payload = bytearray()
    header: dict[str, Any] = {}
    for name, shape, raw in tensors:
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + payload
    )
    return root


def _single_tensor(
    root: Path, name: str, values: list[float], shape: list[int] | None = None
) -> Path:
    return _write_model(root, [(name, shape or [len(values)], _f32(*values))])


def test_conflict_metrics_match_hand_computed_deltas(tmp_path: Path) -> None:
    name = "transformer.h.0.mlp.c_fc.weight"
    base = _single_tensor(tmp_path / "base", name, [0, 0, 0])
    model_a = _single_tensor(tmp_path / "a", name, [1, -1, 0])
    model_b = _single_tensor(tmp_path / "b", name, [-1, 1, 0])

    report = radar_checkpoints(base, model_a, model_b)
    _assert_report_matches_shared_schema(report, "conflict-radar-report.v1.schema.json")

    row = report["tensors"][0]
    metrics = row["metrics"]
    assert report["schemaVersion"] == "1.0"
    assert report["operation"] == "conflict-radar"
    assert row["status"] == "matched"
    assert metrics["deltaAL2"] == pytest.approx(math.sqrt(2))
    assert metrics["deltaBL2"] == pytest.approx(math.sqrt(2))
    assert metrics["relativeDeltaA"] > 1e11
    assert metrics["relativeDeltaB"] > 1e11
    assert metrics["deltaCosineSimilarity"] == pytest.approx(-1)
    assert metrics["signConflictRate"] == pytest.approx(1)
    assert metrics["activeOverlapFraction"] == pytest.approx(2 / 3)
    assert metrics["magnitudeRatio"] == pytest.approx(1)
    assert metrics["classification"] == "high_conflict"


def test_radar_global_tensor_has_explicit_null_layer_index(tmp_path: Path) -> None:
    name = "lm_head.weight"
    base = _single_tensor(tmp_path / "base", name, [0, 0])
    model_a = _single_tensor(tmp_path / "a", name, [1, 0])
    model_b = _single_tensor(tmp_path / "b", name, [0, 1])

    report = radar_checkpoints(base, model_a, model_b)

    _assert_report_matches_shared_schema(report, "conflict-radar-report.v1.schema.json")
    assert report["tensors"][0]["layerIndex"] is None
    assert report["tensors"][0]["component"] == "lm_head"


@pytest.mark.parametrize(
    ("a_values", "b_values", "expected_class", "expected_conflicts"),
    [
        ([1, 1], [2, 2], "aligned", 0),
        ([1, 0], [0, 1], "orthogonal", None),
        ([1, 0], [-0.2, 1], "mild_conflict", 1),
        ([1, 0], [0, 0], "single_sided", None),
        ([0, 0], [0, 0], "dormant", None),
    ],
)
def test_classification_covers_aligned_orthogonal_conflicting_and_dormant(
    tmp_path: Path,
    a_values: list[float],
    b_values: list[float],
    expected_class: str,
    expected_conflicts: float | None,
) -> None:
    name = "transformer.h.0.mlp.c_fc.weight"
    base = _single_tensor(tmp_path / "base", name, [0, 0])
    model_a = _single_tensor(tmp_path / "a", name, a_values)
    model_b = _single_tensor(tmp_path / "b", name, b_values)

    report = radar_checkpoints(base, model_a, model_b)

    metrics = report["tensors"][0]["metrics"]
    assert metrics["classification"] == expected_class
    if expected_conflicts is None:
        assert metrics["signConflictRate"] is None
    else:
        assert metrics["signConflictRate"] == pytest.approx(expected_conflicts)


def test_radar_vocab_resize_uses_common_prefix_for_each_candidate(
    tmp_path: Path,
) -> None:
    name = "model.embed_tokens.weight"
    base = _single_tensor(tmp_path / "base", name, [1, 2, 3, 4], [2, 2])
    model_a = _single_tensor(tmp_path / "a", name, [1, 2, 3, 4, 9, 9], [3, 2])
    model_b = _single_tensor(tmp_path / "b", name, [1, 2, 3, 4, 8, 8, 7, 7], [4, 2])

    report = radar_checkpoints(base, model_a, model_b)

    row = report["tensors"][0]
    assert row["status"] == "vocabResized"
    assert row["addedRowsBase"] == 0
    assert row["addedRowsModelA"] == 1
    assert row["addedRowsModelB"] == 2
    assert row["metrics"]["deltaAL2"] == 0
    assert row["metrics"]["deltaBL2"] == 0
    assert report["summary"]["vocabResizedTensorCount"] == 1


@pytest.mark.parametrize(
    ("present_sources", "expected_status", "expected_missing"),
    [
        ({"base", "modelB"}, "missingInModelA", ["modelA"]),
        ({"base", "modelA"}, "missingInModelB", ["modelB"]),
        ({"base"}, "missingInBothCandidates", ["modelA", "modelB"]),
        ({"modelA", "modelB"}, "missingInBase", ["base"]),
        ({"modelB"}, "missingInBase", ["base", "modelA"]),
        ({"modelA"}, "missingInBase", ["base", "modelB"]),
    ],
)
def test_radar_missing_source_status_and_counters_cover_each_role(
    tmp_path: Path,
    present_sources: set[str],
    expected_status: str,
    expected_missing: list[str],
) -> None:
    name = "transformer.h.0.mlp.c_fc.weight"
    paths: dict[str, Path] = {}
    values = {"base": [0.0], "modelA": [1.0], "modelB": [2.0]}
    for source, directory in (("base", "base"), ("modelA", "a"), ("modelB", "b")):
        tensor_name = name if source in present_sources else "unrelated"
        paths[source] = _single_tensor(
            tmp_path / directory, tensor_name, values[source]
        )

    report = radar_checkpoints(
        paths["base"], paths["modelA"], paths["modelB"], tensor_patterns=[name]
    )

    row = report["tensors"][0]
    assert row["status"] == expected_status
    assert row["missingSources"] == expected_missing
    assert "metrics" not in row
    assert report["summary"]["missingInBaseCount"] == int("base" in expected_missing)
    assert report["summary"]["missingInTargetCount"] == 0
    assert report["summary"]["missingInModelACount"] == int(
        "modelA" in expected_missing
    )
    assert report["summary"]["missingInModelBCount"] == int(
        "modelB" in expected_missing
    )


def test_head_slices_use_explicit_config_dimensions_and_are_reported(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    configuration = {
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 8,
        "vocab_size": 8,
    }
    base = _write_model(
        tmp_path / "base", [(name, [4, 4], _f32(*([0] * 16)))], config=configuration
    )
    model_a = _write_model(
        tmp_path / "a", [(name, [4, 4], _f32(*([1] * 16)))], config=configuration
    )
    model_b = _write_model(
        tmp_path / "b", [(name, [4, 4], _f32(*([2] * 16)))], config=configuration
    )

    report = radar_checkpoints(base, model_a, model_b, include_heads=True)

    _assert_report_matches_shared_schema(report, "conflict-radar-report.v1.schema.json")
    q_slices = [
        item for item in report.get("headSlices", []) if item["tensorName"] == name
    ]
    assert [item["headIndex"] for item in q_slices] == [0, 1]
    assert all(item["component"] == "attn_q" for item in q_slices)
    assert all(item["metrics"]["classification"] == "aligned" for item in q_slices)
    assert report["limitsApplied"]["maxHeadSlices"] == 25_000


def test_radar_head_slices_are_skipped_for_different_layouts_but_metrics_remain(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    base_configuration = {
        "model_type": "llama",
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
    }
    alternative_configuration = {
        "model_type": "llama",
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 1,
    }
    base = _write_model(
        tmp_path / "base",
        [(name, [4, 4], _f32(*([0] * 16)))],
        config=base_configuration,
    )
    model_a = _write_model(
        tmp_path / "a",
        [(name, [4, 4], _f32(*([1] * 16)))],
        config=alternative_configuration,
    )
    model_b = _write_model(
        tmp_path / "b",
        [(name, [4, 4], _f32(*([2] * 16)))],
        config=base_configuration,
    )

    report = radar_checkpoints(base, model_a, model_b, include_heads=True)

    _assert_report_matches_shared_schema(report, "conflict-radar-report.v1.schema.json")
    assert report["headSlices"] == []
    row = report["tensors"][0]
    assert row["status"] == "matched"
    assert row["metrics"]["deltaAL2"] == pytest.approx(4)
    warning = next(
        item for item in report["warnings"] if item["code"] == "head_layout_mismatch"
    )
    assert "(query_heads, key_value_heads, head_dim)" in warning["message"]


def test_radar_head_slices_are_skipped_when_a_source_layout_is_incomplete(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    configuration = {
        "model_type": "llama",
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
    }
    incomplete_configuration = {"model_type": "llama"}
    base = _write_model(
        tmp_path / "base",
        [(name, [4, 4], _f32(*([0] * 16)))],
        config=configuration,
    )
    model_a = _write_model(
        tmp_path / "a",
        [(name, [4, 4], _f32(*([1] * 16)))],
        config=configuration,
    )
    model_b = _write_model(
        tmp_path / "b",
        [(name, [4, 4], _f32(*([2] * 16)))],
        config=incomplete_configuration,
    )

    report = radar_checkpoints(base, model_a, model_b, include_heads=True)

    _assert_report_matches_shared_schema(report, "conflict-radar-report.v1.schema.json")
    assert report["headSlices"] == []
    assert report["tensors"][0]["status"] == "matched"
    assert "metrics" in report["tensors"][0]
    assert any(item["code"] == "head_layout_unavailable" for item in report["warnings"])
