from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from alter_engine import cli
from alter_engine.errors import EngineError


def _arguments(**overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "path": "unused-model",
        "max_model_bytes": 1_000_000,
        "evaluation": None,
        "prompt": "hello",
        "target_token": "world",
        "metric": None,
        "negative_token": None,
        "intervention": "mlp-channel-ablation",
        "layer": 0,
        "channel": 0,
        "head": None,
        "component": None,
        "scale": None,
        "tensor": None,
        "flat_index": None,
        "mask_value": None,
        "token_positions": None,
        "device": "cpu",
        "max_memory": 1_000_000,
        "max_gpu_memory": 0,
        "max_context": 16,
        "max_examples": 4,
        "max_forward_passes": 8,
        "timeout": 30,
    }
    return argparse.Namespace(**(defaults | overrides))


def _mock_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "inspect_model", lambda _path, max_model_bytes: {"modelId": "fixture"})


def test_cli_parser_exposes_metric_and_layerless_weight_mask_flags() -> None:
    args = cli._parser().parse_args([
        "experiment", "run", "model",
        "--intervention", "weight-masking",
        "--tensor", "h.0.mlp.c_fc.weight",
        "--flat-index", "0",
        "--mask-value", "0.25",
        "--metric", "logit-difference",
        "--negative-token", "tiny",
        "--prompt", "hello",
        "--target-token", "world",
    ])
    assert args.layer is None
    assert args.intervention == "weight-masking"
    assert args.flat_index == 0
    assert args.mask_value == 0.25
    assert args.metric == "logit-difference"


def test_cli_builds_weight_mask_without_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_manifest(monkeypatch)
    args = _arguments(
        intervention="weight-masking",
        layer=None,
        channel=None,
        tensor="h.0.mlp.c_fc.weight",
        flat_index=12,
        mask_value=0.5,
    )

    spec, model_path = cli._spec_from_args(args)

    assert model_path.endswith("unused-model")
    assert spec["interventions"] == [{
        "kind": "weight-masking",
        "tensorName": "h.0.mlp.c_fc.weight",
        "flatIndex": 12,
        "maskValue": 0.5,
    }]


def test_cli_requires_weight_name_and_index_and_rejects_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_manifest(monkeypatch)
    incomplete = _arguments(intervention="weight-masking", layer=None, tensor="h.0.mlp.c_fc.weight")
    with pytest.raises(EngineError, match="requires --tensor and --flat-index"):
        cli._spec_from_args(incomplete)

    with_layer = _arguments(
        intervention="weight-masking", layer=0, tensor="h.0.mlp.c_fc.weight", flat_index=0,
    )
    with pytest.raises(EngineError, match="not valid for weight-masking"):
        cli._spec_from_args(with_layer)


def test_cli_accepts_negative_token_only_for_logit_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_manifest(monkeypatch)
    invalid = _arguments(metric="target-token-probability", negative_token="tiny")
    with pytest.raises(EngineError, match="only valid with --metric logit-difference"):
        cli._spec_from_args(invalid)

    valid = _arguments(metric="logit-difference", negative_token="tiny")
    spec, _ = cli._spec_from_args(valid)
    assert spec["evaluation"]["negativeTokenText"] == "tiny"


def test_cli_keeps_evaluation_file_metrics_and_rejects_duplicate_negative(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _mock_manifest(monkeypatch)
    monkeypatch.setattr(cli, "_read_evaluation", lambda _path: {
        "metric": "logit-difference",
        "negativeTokenId": 3,
        "examples": [{"inputText": "hello", "targetTokenId": 2}],
    })
    args = _arguments(evaluation=str(tmp_path / "evaluation.json"))
    spec, _ = cli._spec_from_args(args)
    assert spec["evaluation"]["metric"] == "logit-difference"
    assert spec["evaluation"]["negativeTokenId"] == 3

    duplicate = _arguments(evaluation=str(tmp_path / "evaluation.json"), metric="logit-difference", negative_token="tiny")
    with pytest.raises(EngineError, match="Do not combine --negative-token"):
        cli._spec_from_args(duplicate)
