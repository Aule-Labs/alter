from __future__ import annotations

import argparse
import builtins
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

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


def test_top_level_inspect_uses_metadata_only_reader(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    report = {
        "spec": {"familyId": "gpt2", "modelType": "gpt2"},
        "attentionLayout": {"queryHeads": 2, "kvHeads": 2, "headDim": 2},
        "parameterCount": 4,
        "parameterCountConfidence": "exact",
        "layerCount": 1,
        "tensorCount": 1,
        "tensorBytes": 16,
        "supportStatus": "supported",
        "warnings": [],
    }
    calls: list[tuple[str, int]] = []

    def metadata_reader(path: str, *, max_model_bytes: int) -> dict[str, object]:
        calls.append((path, max_model_bytes))
        return report

    monkeypatch.setattr(cli, "inspect_model_metadata", metadata_reader)
    monkeypatch.setattr(cli, "inspect_model", lambda *_args, **_kwargs: pytest.fail("metadata CLI must not load model weights"))

    assert cli.main(["inspect", "local-model", "--max-model-bytes", "1234", "--json"]) == 0
    assert calls == [("local-model", 1234)]
    assert json.loads(capsys.readouterr().out) == report


def test_top_level_inspect_formats_unknown_metadata_counts(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    report = {
        "spec": {"familyId": "unknown", "modelType": None},
        "attentionLayout": {"queryHeads": None, "kvHeads": None, "headDim": None},
        "parameterCount": None,
        "parameterCountConfidence": "unknown",
        "layerCount": None,
        "tensorCount": 0,
        "tensorBytes": None,
        "supportStatus": "unknown",
        "warnings": ["Model metadata is incomplete."],
    }
    monkeypatch.setattr(cli, "inspect_model_metadata", lambda _path, **_kwargs: report)

    assert cli.main(["inspect", "incomplete-model"]) == 0
    output = capsys.readouterr().out
    assert "Parameters: unknown (unknown)" in output
    assert "Tensor storage described by headers: unknown bytes" in output
    assert "Family: unknown" in output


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


def test_evaluation_json_reader_enforces_byte_limit_before_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text('{"examples": []}', encoding="utf-8")
    assert cli._read_evaluation(str(evaluation_path))["examples"] == []

    monkeypatch.setattr(cli, "_MAX_EVALUATION_BYTES", 20)
    evaluation_path.write_bytes(b'{"examples": []}     ')
    with pytest.raises(EngineError) as oversized:
        cli._read_evaluation(str(evaluation_path))
    assert oversized.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert oversized.value.details == {"maxBytes": 20}


@pytest.mark.parametrize("payload", [
    b'{"metric":"cross-entropy","metric":"perplexity","examples":[]}',
    b'{"examples":[{"inputText":"hello","targetText":"one","targetText":"two"}]}',
])
def test_evaluation_json_reader_rejects_duplicate_keys(payload: bytes, tmp_path: Path) -> None:
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_bytes(payload)

    with pytest.raises(EngineError) as duplicate:
        cli._read_evaluation(str(evaluation_path))
    assert duplicate.value.code == "INVALID_REQUEST"
    assert "duplicate JSON object key" in duplicate.value.details["reason"]


def test_dataset_jsonl_reader_enforces_example_file_and_line_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text('{"prompt":"one"}\n{"prompt":"two"}\n', encoding="utf-8")
    with pytest.raises(EngineError) as example_limit:
        cli._read_jsonl_dataset(str(dataset_path), max_examples=1)
    assert example_limit.value.code == "MEMORY_BUDGET_EXCEEDED"

    monkeypatch.setattr(cli, "_MAX_DATASET_BYTES", 10)
    with pytest.raises(EngineError) as file_limit:
        cli._read_jsonl_dataset(str(dataset_path), max_examples=10)
    assert file_limit.value.code == "MEMORY_BUDGET_EXCEEDED"

    monkeypatch.setattr(cli, "_MAX_DATASET_BYTES", 100)
    monkeypatch.setattr(cli, "_MAX_DATASET_LINE_BYTES", 8)
    dataset_path.write_bytes(b'{"prompt":"too long"}\n')
    with pytest.raises(EngineError) as line_limit:
        cli._read_jsonl_dataset(str(dataset_path), max_examples=10)
    assert line_limit.value.code == "MEMORY_BUDGET_EXCEEDED"


def test_dataset_jsonl_reader_rejects_invalid_utf8(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_bytes(b'{"prompt":"\xff"}\n')
    with pytest.raises(EngineError) as invalid_encoding:
        cli._read_jsonl_dataset(str(dataset_path))
    assert invalid_encoding.value.code == "INVALID_REQUEST"

    dataset_path.write_text('{"prompt":"hello","metadata":{"score":NaN}}\n', encoding="utf-8")
    with pytest.raises(EngineError) as nonstandard_number:
        cli._read_jsonl_dataset(str(dataset_path))
    assert nonstandard_number.value.code == "INVALID_REQUEST"

    dataset_path.write_text('{"prompt":"first","prompt":"second"}\n', encoding="utf-8")
    with pytest.raises(EngineError) as duplicate_key:
        cli._read_jsonl_dataset(str(dataset_path))
    assert duplicate_key.value.code == "INVALID_REQUEST"


def test_dataset_command_rejects_negative_token_for_non_logit_metric(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _mock_manifest(monkeypatch)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"prompt":"hello","target":"world"}\n', encoding="utf-8")
    args = argparse.Namespace(
        path="unused-model",
        max_model_bytes=1_000_000,
        dataset=str(dataset),
        max_examples=4,
        negative_token="tiny",
        metric="target-token-probability",
    )
    with pytest.raises(EngineError) as invalid_metric:
        cli._experiment_dataset(args)
    assert invalid_metric.value.code == "INVALID_REQUEST"


def test_doctor_only_lists_native_operations_when_dependencies_are_available(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    original_import = builtins.__import__

    def import_without_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch":
            raise ImportError("torch intentionally unavailable in this test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_torch)

    def missing_package(name: str) -> str:
        raise cli.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(cli.importlib.metadata, "version", missing_package)
    assert cli._doctor(as_json=True) == 1
    info = json.loads(capsys.readouterr().out)
    assert info["nativeBackendAvailable"] is False
    assert info["operations"] == ["safetensors-inspection", "tensor-statistics"]
    assert not info["dependencyChecks"]["torch"]["compatible"]


def test_doctor_reports_incompatible_and_compatible_native_dependency_versions(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    torch_module = ModuleType("torch")
    torch_module.__version__ = "2.3.1"
    torch_module.cuda = SimpleNamespace(is_available=lambda: False)
    torch_module.version = SimpleNamespace(cuda=None)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    versions = {"transformers": "4.44.9", "safetensors": "0.3.9"}
    monkeypatch.setattr(cli.importlib.metadata, "version", lambda name: versions[name])

    assert cli._doctor(as_json=True) == 1
    incompatible = json.loads(capsys.readouterr().out)
    assert incompatible["nativeBackendAvailable"] is False
    assert incompatible["dependencyChecks"]["torch"]["required"] == ">=2.4"
    assert incompatible["dependencyChecks"]["transformers"]["compatible"] is False
    assert incompatible["operations"] == ["safetensors-inspection", "tensor-statistics"]

    torch_module.__version__ = "2.4.0+cpu"
    versions.update(transformers="4.45.0", safetensors="0.4.0")
    assert cli._doctor(as_json=True) == 0
    compatible = json.loads(capsys.readouterr().out)
    assert compatible["nativeBackendAvailable"] is True
    assert compatible["operations"][-2:] == ["activation-capture", "activation-patching"]


def test_doctor_rejects_prerelease_at_minimum_version() -> None:
    assert cli._version_is_compatible("4.45.0rc1", minimum=(4, 45)) is False
    assert cli._version_is_compatible("4.45.0+local", minimum=(4, 45)) is True
    assert cli._version_is_compatible("5.0.0rc1", minimum=(4, 45), maximum_exclusive=(5,)) is False


@pytest.mark.parametrize("seed", [-(1 << 53) + 1, (1 << 53) - 1])
def test_dataset_cli_passes_safe_seed_boundaries(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    _mock_manifest(monkeypatch)
    monkeypatch.setattr(cli, "_read_jsonl_dataset", lambda *_args, **_kwargs: [
        {"id": "row", "prompt": "hello", "target": "world"},
    ])
    captured: dict[str, object] = {}

    def fake_run(request: dict[str, object], **_kwargs: object) -> dict[str, object]:
        captured.update(request)
        return {
            "experimentId": "dataset-seed",
            "status": "completed",
            "completedCount": 1,
            "exampleCount": 1,
            "aggregate": {"deltaMean": 0.1, "deltaMedian": 0.1},
        }

    monkeypatch.setattr(cli, "run_dataset_experiment", fake_run)
    args = cli._parser().parse_args([
        "experiment", "dataset", "unused-model",
        "--dataset", "unused.jsonl",
        "--intervention", "attention-head-ablation",
        "--layer", "0",
        "--head", "0",
        "--seed", str(seed),
    ])

    assert cli._experiment_dataset(args) == 0
    assert captured["evaluation"]["seed"] == seed  # type: ignore[index]


@pytest.mark.parametrize("seed", [-(1 << 53), 1 << 53])
def test_dataset_cli_rejects_seed_outside_safe_integer_range(seed: int) -> None:
    with pytest.raises(EngineError) as error:
        cli._experiment_dataset(argparse.Namespace(seed=seed))
    assert error.value.code == "INVALID_REQUEST"
