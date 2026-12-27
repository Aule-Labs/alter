from __future__ import annotations

import argparse
import builtins
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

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


def test_cli_parser_exposes_bounded_gpt2_model_evaluation() -> None:
    args = cli._parser().parse_args([
        "model", "evaluate", "model-directory",
        "--input", "evaluation.json",
        "--max-target-tokens", "64",
        "--max-forward-passes", "40",
        "--timeout", "12",
        "--json",
    ])
    assert args.model_command == "evaluate"
    assert args.path == "model-directory"
    assert args.max_target_tokens == 64
    assert args.max_forward_passes == 40
    assert args.timeout == 12
    assert args.handler is cli._model_evaluate


def test_cli_parser_exposes_history_bound_original_checkpoint_restore() -> None:
    args = cli._parser().parse_args([
        "experiment", "restore-original", "original-model",
        "--exported", "optimized-model",
        "--destination", "restored-model",
        "--json",
    ])
    assert args.experiment_command == "restore-original"
    assert args.original == "original-model"
    assert args.exported == "optimized-model"
    assert args.destination == "restored-model"
    assert args.handler is cli._experiment_restore_original


def test_restore_original_cli_calls_engine_and_emits_verified_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = {
        "schemaVersion": "1.0",
        "operation": "checkpoint-restore-original",
        "modelId": "fixture-gpt2",
        "historyId": "fixture-history",
        "originalCheckpoint": {"algorithm": "sha256", "files": [], "sha256": "a" * 64},
        "destination": "/tmp/restored-model",
        "contentVerified": True,
    }
    seen: dict[str, str] = {}

    def restore(original_model_path: str, optimized_model_path: str, destination: str) -> dict:
        seen.update({"original": original_model_path, "optimized": optimized_model_path, "destination": destination})
        return expected

    monkeypatch.setattr(cli, "restore_original_checkpoint", restore)

    result = cli.main([
        "experiment", "restore-original", "original-model",
        "--exported", "optimized-model", "--destination", "restored-model", "--json",
    ])

    assert result == 0
    assert seen == {"original": "original-model", "optimized": "optimized-model", "destination": "restored-model"}
    assert json.loads(capsys.readouterr().out) == expected


def test_model_evaluate_cli_reads_exact_request_and_writes_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = {
        "schemaVersion": "1.0",
        "evaluationId": "cli-sequence",
        "mode": "sequence",
        "examples": [{"inputText": "hello", "targetText": " world"}],
    }
    raw = b'{"schemaVersion":"1.0","evaluationId":"cli-sequence","mode":"sequence","examples":[{"inputText":"hello","targetText":" world"}]}'
    seen: dict[str, object] = {}
    report = {
        "schemaVersion": "1.0",
        "operation": "gpt2-evaluation",
        "evaluationId": "cli-sequence",
        "modelId": "fixture",
        "mode": "sequence",
        "metrics": {"meanTokenNll": 0.5, "exactMatchAccuracy": 0.0},
        "resourceUsage": {"forwardPasses": 2, "elapsedMs": 12.5},
    }
    monkeypatch.setattr(cli, "read_evaluation_request", lambda _path: (request, raw))

    def evaluate(model_path: str, evaluation_request: dict, **kwargs: object) -> dict:
        seen.update({"modelPath": model_path, "request": evaluation_request, **kwargs})
        return report

    monkeypatch.setattr(cli, "evaluate_gpt2", evaluate)
    output_path = tmp_path / "evaluation-result.json"

    exit_code = cli.main([
        "model", "evaluate", "model-directory", "--input", str(tmp_path / "evaluation.json"),
        "--output", str(output_path), "--max-target-tokens", "32", "--timeout", "10", "--json",
    ])

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == report
    assert json.loads(output_path.read_text(encoding="utf-8")) == report
    assert seen["modelPath"].endswith("model-directory")
    assert seen["request"] == request
    assert seen["request_bytes"] == raw
    assert seen["max_target_tokens"] == 32
    assert seen["max_operation_ms"] == 10_000


def test_cli_rejects_gpu_device_flags_and_no_longer_exposes_gpu_budget_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        cli._parser().parse_args([
            "experiment", "run", "model",
            "--intervention", "mlp-channel-ablation",
            "--layer", "0",
            "--device", "cuda",
        ])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err

    with pytest.raises(SystemExit) as help_error:
        cli._parser().parse_args(["experiment", "run", "--help"])
    assert help_error.value.code == 0
    help_text = capsys.readouterr().out
    assert "Native execution is CPU-only" in help_text
    assert "--max-gpu-memory" not in help_text


def test_optimizer_cli_uses_request_file_cpu_only_and_json_envelope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = {
        "operation": "autonomous-optimization",
        "optimizationId": "test-opt",
        "status": "no-candidate",
        "proposedInterventions": [],
        "acceptedInterventions": [],
        "heldOut": None,
        "limitations": [],
    }
    calls = []

    def fake_optimizer(request, *, model_path, device_name, progress):
        calls.append((request, model_path, device_name))
        progress({"stage": "development-search-start", "candidateCount": 1})
        return result

    monkeypatch.setattr(cli, "run_autonomous_optimization", fake_optimizer)
    request_file = tmp_path / "request.json"
    request_file.write_text('{"request":"payload"}', encoding="utf-8")
    output_file = tmp_path / "result.json"

    exit_code = cli.main([
        "experiment", "optimize", "model-directory", "--request", str(request_file),
        "--output", str(output_file), "--device", "cpu", "--json",
    ])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == {"result": result}
    assert 'alter optimize progress: {"stage":"development-search-start","candidateCount":1}' in captured.err
    assert json.loads(output_file.read_text(encoding="utf-8")) == result
    assert calls[0][0] == {"request": "payload"}
    assert calls[0][1].endswith("model-directory")
    assert calls[0][2] == "cpu"


def test_optimizer_cli_saves_rejected_result_before_requested_export_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = {
        "operation": "autonomous-optimization",
        "optimizationId": "rejected-opt",
        "status": "rejected",
        "proposedInterventions": [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}],
        "acceptedInterventions": [],
        "heldOut": {"objectivePassed": False},
        "limitations": ["The held-out gate failed."],
    }

    monkeypatch.setattr(cli, "run_autonomous_optimization", lambda *_args, **_kwargs: result)

    def reject_export(*_args, **_kwargs):
        raise EngineError("INVALID_REQUEST", "Only an accepted optimization result can be exported.")

    monkeypatch.setattr(cli, "export_optimized_checkpoint", reject_export)
    request_file = tmp_path / "request.json"
    request_file.write_text("{}", encoding="utf-8")
    output_file = tmp_path / "rejected-result.json"

    exit_code = cli.main([
        "experiment", "optimize", "model-directory", "--request", str(request_file),
        "--output", str(output_file), "--export-checkpoint", str(tmp_path / "optimized"), "--json",
    ])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "Only an accepted optimization result can be exported" in captured.err
    assert json.loads(output_file.read_text(encoding="utf-8")) == result


def test_optimizer_cli_exports_accepted_stack_to_requested_destination(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = {
        "operation": "autonomous-optimization",
        "optimizationId": "accepted-opt",
        "status": "accepted",
        "proposedInterventions": [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}],
        "acceptedInterventions": [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}],
        "heldOut": {"objectivePassed": True},
        "limitations": [],
    }
    optimizer_calls = []
    export_calls = []
    monkeypatch.setattr(cli, "run_autonomous_optimization", lambda request, **kwargs: optimizer_calls.append((request, kwargs)) or result)

    def export(model_path, exported_result, destination, *, device_name, optimization_request, request_bytes, result_bytes, export_id):
        export_calls.append((model_path, exported_result, destination, device_name, optimization_request, request_bytes, result_bytes, export_id))
        return {"destination": str(destination), "executionVerified": True}

    monkeypatch.setattr(cli, "export_optimized_checkpoint", export)
    request_file = tmp_path / "request.json"
    request_file.write_text("{}", encoding="utf-8")
    output_file = tmp_path / "accepted-result.json"
    checkpoint_dir = tmp_path / "optimized-model"

    exit_code = cli.main([
        "experiment", "optimize", "model-directory", "--request", str(request_file),
        "--output", str(output_file), "--export-checkpoint", str(checkpoint_dir), "--json",
    ])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert json.loads(captured.out) == {"result": result}
    assert "alter optimize checkpoint exported" in captured.err
    assert json.loads(output_file.read_text(encoding="utf-8")) == result
    assert optimizer_calls[0][0] == {}
    assert len(export_calls) == 1
    assert export_calls[0][:4] == (str(Path("model-directory").resolve()), result, str(checkpoint_dir), "cpu")
    assert export_calls[0][4] == {}
    assert export_calls[0][5] == request_file.read_bytes()
    assert export_calls[0][6] == output_file.read_bytes()
    assert export_calls[0][7] is None


def test_checkpoint_export_cli_reads_request_and_result_and_emits_versioned_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = {"schemaVersion": "1.0", "optimizationId": "opt-1"}
    result = {"schemaVersion": "1.0", "operation": "autonomous-optimization", "optimizationId": "opt-1", "status": "accepted"}
    request_file = tmp_path / "request.json"
    result_file = tmp_path / "result.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    result_file.write_text(json.dumps(result), encoding="utf-8")
    calls = []
    exported = {
        "schemaVersion": "1.0",
        "exportId": "queue-export-1",
        "modelId": "model-id",
        "optimizationId": "opt-1",
        "sourceCheckpointSha256": "a" * 64,
        "outputCheckpoint": {"algorithm": "sha256", "files": [{"file": "model.safetensors", "sizeBytes": 1, "sha256": "b" * 64}], "sha256": "c" * 64},
        "executionVerified": True,
        "maxAbsLogitDifference": 0.0,
        "absoluteTolerance": 1e-5,
        "history": {"schemaVersion": "1.0", "historyId": "queue-export-1:history:v1", "modelId": "model-id", "sourceCheckpoint": {}, "currentCheckpoint": {}, "modifications": []},
    }

    def export(model_path, optimization_result, destination, **kwargs):
        calls.append((model_path, optimization_result, destination, kwargs))
        return exported

    monkeypatch.setattr(cli, "export_optimized_checkpoint", export)
    destination = tmp_path / "new-checkpoint"
    assert cli.main([
        "experiment", "export-checkpoint", "model-directory",
        "--request", str(request_file), "--result", str(result_file),
        "--destination", str(destination), "--export-id", "queue-export-1", "--json",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == exported
    assert calls == [(
        str(Path("model-directory").resolve()),
        result,
        str(destination),
        {
            "device_name": "cpu",
            "optimization_request": request,
            "request_bytes": request_file.read_bytes(),
            "result_bytes": result_file.read_bytes(),
            "export_id": "queue-export-1",
        },
    )]

    plain_destination = tmp_path / "plain-checkpoint"
    assert cli.main([
        "experiment", "export-checkpoint", "model-directory",
        "--request", str(request_file), "--result", str(result_file),
        "--destination", str(plain_destination), "--export-id", "queue-export-1",
    ]) == 0
    plain_output = capsys.readouterr().out
    assert f"Checkpoint exported: {plain_destination}" in plain_output
    assert f"History: {tmp_path / 'plain-checkpoint.alter-history.v1.json'}" in plain_output
    assert "Interventions: 0" in plain_output


def test_checkpoint_export_cli_executes_real_fixture_and_writes_history_sidecar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_checkpoint_export import _accepted_inputs, _json_bytes
    from test_experiments import create_tiny_gpt2_with_tokenizer

    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    request, result = _accepted_inputs(
        model_path,
        [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}],
    )
    request_file = tmp_path / "optimization-request.json"
    result_file = tmp_path / "optimization-result.json"
    request_file.write_bytes(_json_bytes(request))
    result_file.write_bytes(_json_bytes(result))
    destination = tmp_path / "cli-exported-model"

    assert cli.main([
        "experiment", "export-checkpoint", str(model_path),
        "--request", str(request_file), "--result", str(result_file),
        "--destination", str(destination), "--export-id", "cli-export-test", "--json",
    ]) == 0

    exported = json.loads(capsys.readouterr().out)
    assert exported["schemaVersion"] == "1.0"
    assert exported["exportId"] == "cli-export-test"
    assert exported["executionVerified"] is True
    assert exported["history"]["modifications"][0]["reproducibility"]["requestSha256"] == hashlib.sha256(request_file.read_bytes()).hexdigest()
    sidecar = tmp_path / f"{destination.name}.alter-history.v1.json"
    assert json.loads(sidecar.read_text(encoding="utf-8")) == exported["history"]


def test_optimizer_cli_requires_cpu_and_exposes_bounded_help(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli._parser().parse_args([
        "experiment", "optimize", "model", "--request", "request.json",
        "--export-checkpoint", "optimized-model", "--json",
    ])
    assert args.device == "cpu"
    assert args.export_checkpoint == "optimized-model"
    with pytest.raises(SystemExit) as help_error:
        cli._parser().parse_args(["experiment", "optimize", "--help"])
    assert help_error.value.code == 0
    output = capsys.readouterr().out
    assert "development" in output
    assert "held-out" in output
    assert "--request" in output
    assert "--export-checkpoint" in output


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
    assert "autonomous-optimization" in compatible["operations"]
    assert compatible["operations"][-2:] == ["activation-capture", "activation-patching"]
    assert compatible["nativeComputeDevice"] == "cpu"
    assert compatible["cudaAvailable"] is None
    assert compatible["cudaRuntimeVersion"] is None
    assert compatible["deviceWideFreeGpuBytes"] == {"value": None, "source": "unknown"}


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
