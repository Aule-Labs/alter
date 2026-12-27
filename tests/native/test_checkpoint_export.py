from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from alter_engine.checkpoint_export import (
    export_optimized_checkpoint,
    restore_original_checkpoint,
)
from alter_engine.errors import EngineError
from alter_engine.safetensors import inspect_model
from test_experiments import create_tiny_gpt2_with_tokenizer


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _accepted_inputs(model_path: Path, interventions: list[dict]) -> tuple[dict, dict]:
    manifest = inspect_model(str(model_path))
    model_id = manifest["modelId"]
    objective = {"metric": "target-token-probability", "direction": "maximize", "minimumHeldOutImprovement": 0.05}

    def evaluation_set(dataset_id: str, split: str) -> dict:
        return {
            "evaluation": {"metric": "target-token-probability", "examples": [{"inputText": "hello", "targetTokenId": 1}]},
            "dataset": {"datasetId": dataset_id, "revision": "fixture-1", "split": split, "source": "user-supplied", "examplesSha256": "a" * 64},
        }

    development_regression = {
        "name": "instruction-following",
        "evaluation": evaluation_set("fixture-regression", "development-regression"),
        "direction": "maximize",
        "maxWorsening": 0.1,
    }
    held_out_regression = {
        "name": "instruction-following-heldout",
        "evaluation": evaluation_set("fixture-heldout-regression", "heldout-regression"),
        "direction": "maximize",
        "maxWorsening": 0.1,
    }
    request = {
        "schemaVersion": "1.0",
        "optimizationId": "export-fixture",
        "modelId": model_id,
        "objective": objective,
        "development": evaluation_set("fixture-objective", "development"),
        "developmentRegressionSets": [development_regression],
        "heldOut": evaluation_set("fixture-heldout", "heldout"),
        "heldOutRegressionSets": [held_out_regression],
        "searchSpace": {"interventionKinds": [item["kind"] for item in interventions], "layers": [0], "maxCandidates": 8, "activationScales": [0.65]},
        "maxIterations": len(interventions),
        "statisticalTest": {"alpha": 0.05, "seed": 17, "resamples": 128},
    }
    development_summary = {"metric": "target-token-probability", "value": 0.2, "exampleCount": 4}
    development_modified = {"metric": "target-token-probability", "value": 0.4, "exampleCount": 4}
    regression_summary = {"metric": "target-token-probability", "value": 0.3, "exampleCount": 4}
    iterations = [
        {
            "iteration": index,
            "candidateId": f"fixture-candidate-{index}",
            "candidate": item,
            "development": {"baseline": development_summary, "modified": development_modified, "orientedImprovement": 0.2, "exampleCount": 4},
            "developmentRegressionChecks": [{
                "name": development_regression["name"],
                "baseline": regression_summary,
                "modified": regression_summary,
                "orientedWorsening": 0.0,
                "maxWorsening": 0.1,
                "passed": True,
            }],
            "decision": "accepted",
            "rejectionReason": None,
            "selected": True,
        }
        for index, item in enumerate(interventions, start=1)
    ]
    result = {
        "schemaVersion": "1.0",
        "operation": "autonomous-optimization",
        "optimizationId": "export-fixture",
        "modelId": model_id,
        "sourceCheckpoint": manifest["checkpointContent"],
        "backend": "pytorch-cpu",
        "status": "accepted",
        "objective": objective,
        "iterations": iterations,
        "datasetProvenance": {
            "development": request["development"]["dataset"],
            "developmentRegressionSets": [{"name": development_regression["name"], "dataset": development_regression["evaluation"]["dataset"]}],
            "heldOut": request["heldOut"]["dataset"],
            "heldOutRegressionSets": [{"name": held_out_regression["name"], "dataset": held_out_regression["evaluation"]["dataset"]}],
        },
        "proposedInterventions": interventions,
        "acceptedInterventions": interventions,
        "heldOut": {
            "baseline": development_summary,
            "modified": development_modified,
            "orientedImprovement": 0.2,
            "minimumHeldOutImprovement": 0.05,
            "objectivePassed": True,
            "pairedImprovements": [0.2, 0.2, 0.2, 0.2],
            "statistics": {"method": "fixture", "alpha": 0.05, "seed": 17, "resamples": 128, "sampleCount": 4, "pValue": 0.01, "oneSidedLowerConfidenceBound": 0.1},
        },
        "heldOutRegressionSets": [{"name": held_out_regression["name"], "baseline": regression_summary, "modified": regression_summary, "orientedWorsening": 0.0, "maxWorsening": 0.1, "passed": True}],
        "statisticalSupport": {"status": "supported", "method": "fixture", "alpha": 0.05, "seed": 17, "resamples": 128, "sampleCount": 4, "pValue": 0.01, "oneSidedLowerConfidenceBound": 0.1, "assumptions": []},
        "checkpointMutation": {"occurred": False, "originalPreserved": True},
    }
    return request, result


def _export(model_path: Path, request: dict, result: dict, destination: Path, *, export_id: str | None = None) -> dict:
    return export_optimized_checkpoint(
        str(model_path),
        result,
        str(destination),
        optimization_request=request,
        request_bytes=_json_bytes(request),
        result_bytes=_json_bytes(result),
        export_id=export_id,
    )


def _tree_digest(path: Path) -> dict[str, str]:
    return {
        item.name: hashlib.sha256(item.read_bytes()).hexdigest()
        for item in sorted(path.iterdir(), key=lambda value: value.name)
        if item.is_file()
    }


@pytest.mark.parametrize("intervention", [
    {"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0},
    {"kind": "attention-head-ablation", "layer": 0, "head": 1},
    {"kind": "layer-contribution-ablation", "layer": 0, "component": "mlp"},
    {"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.65},
])
def test_export_reloads_and_executes_exact_global_intervention_mapping(
    intervention: dict,
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    before = _tree_digest(model_path)
    destination = tmp_path / f"exported-{intervention['kind']}"

    request, result = _accepted_inputs(model_path, [intervention])
    exported = _export(model_path, request, result, destination, export_id="fixture-export-001")

    assert exported["executionVerified"] is True
    assert exported["maxAbsLogitDifference"] <= exported["absoluteTolerance"]
    assert exported["exportId"] == "fixture-export-001"
    assert exported["sourceCheckpointSha256"] == inspect_model(str(model_path))["checkpointContent"]["sha256"]
    assert "config.json" in {path.name for path in destination.iterdir()}
    assert "tokenizer_config.json" in {path.name for path in destination.iterdir()}
    assert any(path.name.startswith("model") and path.suffix == ".safetensors" for path in destination.iterdir())
    assert not any(path.name.endswith(".bin") for path in destination.iterdir())

    from alter_engine.family_adapters import detect_adapter
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(destination), local_files_only=True, trust_remote_code=False)
    adapter = detect_adapter({"modelType": "gpt2"})
    assert adapter is not None
    model = adapter.load_local(str(destination), device="cpu")
    model.eval()
    input_ids = tokenizer("hello world", return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits
    assert logits.shape[0] == 1
    assert torch.isfinite(logits).all().item()
    assert inspect_model(str(destination))["architecture"] == "gpt2"
    history_path = destination.parent / f"{destination.name}.alter-history.v1.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert history == exported["history"]
    assert history["sourceCheckpoint"] == result["sourceCheckpoint"]
    assert history["currentCheckpoint"] == exported["outputCheckpoint"]
    assert len(history["modifications"]) == 1
    modification = history["modifications"][0]
    assert modification["method"]["configuration"] == intervention
    assert modification["decision"]["status"] == "accepted"
    assert modification["parentCheckpointSha256"] == history["sourceCheckpoint"]["sha256"]
    assert modification["resultCheckpointSha256"] == history["currentCheckpoint"]["sha256"]
    assert modification["reversal"]["sourceCheckpointSha256"] == history["sourceCheckpoint"]["sha256"]
    assert modification["reproducibility"]["requestSha256"] == hashlib.sha256(_json_bytes(request)).hexdigest()
    assert modification["reproducibility"]["resultSha256"] == hashlib.sha256(_json_bytes(result)).hexdigest()
    assert _tree_digest(model_path) == before


def test_export_rejects_existing_destination_without_touching_it(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    destination = tmp_path / "already-there"
    destination.mkdir()
    marker = destination / "user-file.txt"
    marker.write_text("preserve this", encoding="utf-8")
    request, result = _accepted_inputs(model_path, [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}])

    with pytest.raises(EngineError, match="already exists"):
        _export(model_path, request, result, destination)
    assert marker.read_text(encoding="utf-8") == "preserve this"


def test_export_refuses_existing_history_sidecar_without_creating_checkpoint(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    destination = tmp_path / "reserved-checkpoint"
    history_path = tmp_path / f"{destination.name}.alter-history.v1.json"
    history_path.write_text("keep me", encoding="utf-8")
    request, result = _accepted_inputs(model_path, [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}])

    with pytest.raises(EngineError, match="history sidecar already exists"):
        _export(model_path, request, result, destination)
    assert not destination.exists()
    assert history_path.read_text(encoding="utf-8") == "keep me"


def test_history_hash_chain_tracks_each_prefix_of_a_multi_intervention_stack(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    interventions = [
        {"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0},
        {"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.65},
    ]
    request, result = _accepted_inputs(model_path, interventions)
    destination = tmp_path / "multi-checkpoint"

    exported = _export(model_path, request, result, destination)

    records = exported["history"]["modifications"]
    assert len(records) == 2
    assert records[0]["sequence"] == 1
    assert records[0]["parentCheckpointSha256"] == result["sourceCheckpoint"]["sha256"]
    assert records[1]["sequence"] == 2
    assert records[1]["parentCheckpointSha256"] == records[0]["resultCheckpointSha256"]
    assert records[1]["resultCheckpointSha256"] == exported["outputCheckpoint"]["sha256"]
    assert records[0]["resultCheckpointSha256"] != records[1]["resultCheckpointSha256"]


def test_export_rejects_different_weight_bytes_with_same_model_layout(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    request, result = _accepted_inputs(model_path, [{"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.5}])
    altered_path = tmp_path / "altered-same-layout"
    create_tiny_gpt2_with_tokenizer(altered_path)
    altered_weights = altered_path / "model.safetensors"
    content = bytearray(altered_weights.read_bytes())
    content[-1] ^= 0x01
    altered_weights.write_bytes(content)
    source_manifest = inspect_model(str(model_path))
    altered_manifest = inspect_model(str(altered_path))
    assert source_manifest["modelId"] == altered_manifest["modelId"]
    assert source_manifest["checkpointContent"] != altered_manifest["checkpointContent"]
    destination = tmp_path / "must-not-export"

    with pytest.raises(EngineError, match="Checkpoint content"):
        _export(altered_path, request, result, destination)
    assert not destination.exists()


def test_export_rejects_rejected_or_unrepresentable_interventions_before_creating_destination(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    request, rejected = _accepted_inputs(model_path, [{"kind": "layer-contribution-ablation", "layer": 0, "component": "attn"}])
    rejected["status"] = "rejected"
    with pytest.raises(EngineError, match="Only an accepted"):
        _export(model_path, request, rejected, tmp_path / "rejected-output")

    request, unsupported = _accepted_inputs(model_path, [{"kind": "weight-masking", "layer": 0, "tensorName": "h.0.mlp.c_fc.weight", "flatIndex": 0}])
    destination = tmp_path / "unsupported-output"
    with pytest.raises(EngineError, match="cannot exactly represent"):
        _export(model_path, request, unsupported, destination)
    assert not destination.exists()


def test_restore_original_copies_only_the_history_bound_source_checkpoint(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    original_files = _tree_digest(model_path)
    request, result = _accepted_inputs(model_path, [
        {"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0},
        {"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.65},
    ])
    optimized_path = tmp_path / "optimized-model"
    exported = _export(model_path, request, result, optimized_path, export_id="restore-fixture-001")
    destination = tmp_path / "restored-original"

    restored = restore_original_checkpoint(str(model_path), str(optimized_path), str(destination))

    assert restored["schemaVersion"] == "1.0"
    assert restored["operation"] == "checkpoint-restore-original"
    assert restored["historyId"] == exported["history"]["historyId"]
    assert restored["originalCheckpoint"] == inspect_model(str(model_path))["checkpointContent"]
    assert restored["contentVerified"] is True
    assert _tree_digest(destination) == {
        row["file"].split("/")[-1]: row["sha256"]
        for row in restored["originalCheckpoint"]["files"]
        if "/" not in row["file"]
    }
    assert inspect_model(str(destination))["checkpointContent"] == restored["originalCheckpoint"]
    assert _tree_digest(model_path) == original_files
    assert inspect_model(str(optimized_path))["checkpointContent"] == exported["outputCheckpoint"]
    assert not (destination.parent / f"{destination.name}.alter-history.v1.json").exists()


def test_restore_original_allows_export_manifest_id_to_change(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    request, result = _accepted_inputs(model_path, [{"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0}])
    optimized_path = tmp_path / "optimized-model"
    _export(model_path, request, result, optimized_path, export_id="restore-layout-change-001")

    config_path = optimized_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["_alter_export_manifest_variant"] = "distinct-safe-metadata"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    optimized_manifest = inspect_model(str(optimized_path))
    assert optimized_manifest["modelId"] != inspect_model(str(model_path))["modelId"]

    history_path = optimized_path.parent / f"{optimized_path.name}.alter-history.v1.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    history["currentCheckpoint"] = optimized_manifest["checkpointContent"]
    history["modifications"][-1]["resultCheckpointSha256"] = optimized_manifest["checkpointContent"]["sha256"]
    history_path.write_text(json.dumps(history), encoding="utf-8")

    destination = tmp_path / "restored-original"
    restored = restore_original_checkpoint(str(model_path), str(optimized_path), str(destination))

    assert restored["contentVerified"] is True
    assert restored["originalCheckpoint"] == inspect_model(str(model_path))["checkpointContent"]
    assert inspect_model(str(destination))["checkpointContent"] == restored["originalCheckpoint"]


@pytest.mark.parametrize("tamper", ["wrong-source", "wrong-current", "broken-chain", "duplicate-json-key"])
def test_restore_original_rejects_history_that_does_not_bind_both_checkpoints(
    tmp_path: Path,
    tamper: str,
) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    request, result = _accepted_inputs(model_path, [{"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0}])
    optimized_path = tmp_path / "optimized-model"
    exported = _export(model_path, request, result, optimized_path)
    history_path = optimized_path.parent / f"{optimized_path.name}.alter-history.v1.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if tamper == "wrong-source":
        history["sourceCheckpoint"]["sha256"] = "f" * 64
        history_path.write_text(json.dumps(history), encoding="utf-8")
    elif tamper == "wrong-current":
        history["currentCheckpoint"]["sha256"] = "f" * 64
        history_path.write_text(json.dumps(history), encoding="utf-8")
    elif tamper == "broken-chain":
        history["modifications"][0]["parentCheckpointSha256"] = "f" * 64
        history_path.write_text(json.dumps(history), encoding="utf-8")
    else:
        history_path.write_text('{"schemaVersion":"1.0","schemaVersion":"1.0"}', encoding="utf-8")
    destination = tmp_path / "must-remain-absent"

    with pytest.raises(EngineError):
        restore_original_checkpoint(str(model_path), str(optimized_path), str(destination))

    assert not destination.exists()
    assert inspect_model(str(optimized_path))["checkpointContent"] == exported["outputCheckpoint"]


def test_restore_original_refuses_existing_destination_without_touching_it(tmp_path: Path) -> None:
    model_path = tmp_path / "source-model"
    create_tiny_gpt2_with_tokenizer(model_path)
    request, result = _accepted_inputs(model_path, [{"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0}])
    optimized_path = tmp_path / "optimized-model"
    _export(model_path, request, result, optimized_path)
    destination = tmp_path / "already-there"
    destination.mkdir()
    marker = destination / "user-file.txt"
    marker.write_text("preserve this", encoding="utf-8")

    with pytest.raises(EngineError, match="already exists"):
        restore_original_checkpoint(str(model_path), str(optimized_path), str(destination))

    assert marker.read_text(encoding="utf-8") == "preserve this"
