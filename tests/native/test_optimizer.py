from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from alter_engine import cli, optimizer
from alter_engine.errors import EngineError
from alter_engine.experiments import DEFAULT_BUDGET
from alter_engine.family_adapters import detect_adapter
from test_experiments import create_tiny_gpt2_with_tokenizer

FIXTURE_CHECKPOINT_CONTENT = {
    "algorithm": "sha256",
    "files": [{"file": "model.safetensors", "sizeBytes": 8, "sha256": "a" * 64}],
    "sha256": "b" * 64,
}


def _evaluation_set(evaluation: dict, *, dataset_id: str, split: str) -> dict:
    return {
        "evaluation": evaluation,
        "dataset": {
            "datasetId": dataset_id,
            "revision": "fixture-v1",
            "split": split,
            "source": "user-supplied",
            "examplesSha256": hashlib.sha256(optimizer._jcs_evaluation_bytes(evaluation)).hexdigest(),
        },
    }


def _request(model_id: str = "fixture") -> dict:
    development = {
        "metric": "target-token-probability",
        "examples": [{"inputText": "world hello", "targetTokenId": 1}],
    }
    held_out = {
        "metric": "target-token-probability",
        "examples": [
            {"inputText": "hello", "targetTokenId": 0},
            {"inputText": "world", "targetTokenId": 1},
            {"inputText": "tiny", "targetTokenId": 2},
            {"inputText": "hello world", "targetTokenId": 2},
            {"inputText": "hello tiny", "targetTokenId": 2},
            {"inputText": "tiny world", "targetTokenId": 1},
            {"inputText": "world tiny", "targetTokenId": 2},
            {"inputText": "hello world tiny", "targetTokenId": 2},
        ],
    }
    held_out_regression = {
        "metric": "cross-entropy",
        "examples": [{"inputText": "tiny hello", "targetTokenId": 0}],
    }
    return {
        "schemaVersion": "1.0",
        "optimizationId": "tiny-fixture-opt",
        "modelId": model_id,
        "objective": {
            "metric": "target-token-probability",
            "direction": "maximize",
            "minimumHeldOutImprovement": 0.0,
        },
        "development": _evaluation_set(development, dataset_id="tiny-fixture", split="dev"),
        "developmentRegressionSets": [],
        "heldOut": _evaluation_set(held_out, dataset_id="tiny-fixture", split="held-out"),
        "heldOutRegressionSets": [{
            "name": "token-loss-regression",
            "evaluation": _evaluation_set(held_out_regression, dataset_id="tiny-fixture-regression", split="held-out-regression"),
            "direction": "minimize",
            "maxWorsening": 0.5,
        }],
        "searchSpace": {
            "interventionKinds": ["activation-scaling"],
            "layers": [0],
            "maxCandidates": 2,
            "activationScales": [0.0],
        },
        "maxIterations": 2,
        "statisticalTest": {"alpha": 0.05, "seed": 17, "resamples": 128},
        "resourceBudget": DEFAULT_BUDGET | {
            "maxCandidateComponents": 8,
            "maxEvaluationExamples": 16,
            "maxForwardPasses": 128,
            "maxOperationMs": 120_000,
        },
    }


def test_restricted_jcs_evaluation_spec_vector_matches_exact_bytes_and_hash() -> None:
    evaluation = {
        "metric": "target-token-probability",
        "examples": [{"inputText": "hello", "targetText": " world"}],
    }
    expected = b'{"examples":[{"inputText":"hello","targetText":" world"}],"metric":"target-token-probability"}'
    assert optimizer._jcs_evaluation_bytes(evaluation) == expected
    assert hashlib.sha256(expected).hexdigest() == "3f170c86f2b83bff0cf1f88644738116547e60b7adbba737b74f17a3264d285c"
    shared_vector = {
        "examples": [{"inputText": "2+2?", "targetText": "4"}],
        "metric": "target-token-probability",
        "seed": 17,
    }
    shared_bytes = b'{"examples":[{"inputText":"2+2?","targetText":"4"}],"metric":"target-token-probability","seed":17}'
    assert optimizer._jcs_evaluation_bytes(shared_vector) == shared_bytes
    assert hashlib.sha256(shared_bytes).hexdigest() == "6b1850f7b32c745c55cdaf5e25cd6bcee2f86d608e10829d127badf0920fe28c"
    with pytest.raises(EngineError, match="safe integer range"):
        optimizer._jcs_evaluation_bytes({"metric": "target-token-probability", "examples": [], "seed": 2**53})


def test_search_candidates_are_generated_deterministically_from_inspected_dimensions(tmp_path: Path) -> None:
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    manifest = optimizer.inspect_model(str(model_path))
    search_space = {
        "interventionKinds": ["activation-scaling", "mlp-channel-ablation"],
        "layers": [0],
        "maxCandidates": 4,
        "activationScales": [0.5],
    }
    first = optimizer._generate_candidates(manifest, search_space, {"maxCandidateComponents": 8})
    second = optimizer._generate_candidates(manifest, search_space, {"maxCandidateComponents": 8})
    assert first == second
    assert first == [
        {"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0},
        {"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.5},
        {"kind": "mlp-channel-ablation", "layer": 0, "neuron": 1},
        {"kind": "activation-scaling", "layer": 0, "component": "mlp", "scale": 0.5},
    ]


def test_optimizer_validates_hash_and_disjoint_splits_before_transformers_load(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request()
    request["heldOut"]["dataset"]["examplesSha256"] = "0" * 64
    monkeypatch.setattr(optimizer, "inspect_model", lambda *_args, **_kwargs: {
        "architecture": "gpt2",
        "architectureDetails": {"modelType": "gpt2", "layers": 1, "mlpSize": 16, "attentionHeads": 2},
        "totalFileBytes": 1,
        "modelId": "fixture",
        "checkpointContent": FIXTURE_CHECKPOINT_CONTENT,
    })
    adapter = detect_adapter({"modelType": "gpt2"})
    assert adapter is not None
    monkeypatch.setattr(optimizer, "detect_adapter", lambda _spec: adapter)
    with pytest.raises(EngineError, match="does not match the canonical EvaluationSpec"):
        optimizer.run_autonomous_optimization(request, model_path="not-loaded")

    request = _request()
    request["heldOut"]["evaluation"]["examples"][0] = {"inputText": "world hello", "targetTokenId": 1}
    request["heldOut"]["dataset"]["examplesSha256"] = hashlib.sha256(
        optimizer._jcs_evaluation_bytes(request["heldOut"]["evaluation"])
    ).hexdigest()
    with pytest.raises(EngineError, match="must be disjoint"):
        optimizer.run_autonomous_optimization(request, model_path="not-loaded")


def test_optimizer_rejects_malformed_source_uri_and_alpha_above_point_zero_five_before_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optimizer, "inspect_model", lambda *_args, **_kwargs: {
        "architecture": "gpt2",
        "architectureDetails": {"modelType": "gpt2", "layers": 1, "mlpSize": 16, "attentionHeads": 2},
        "totalFileBytes": 1,
        "modelId": "fixture",
        "checkpointContent": FIXTURE_CHECKPOINT_CONTENT,
    })
    adapter = detect_adapter({"modelType": "gpt2"})
    assert adapter is not None
    monkeypatch.setattr(optimizer, "detect_adapter", lambda _spec: adapter)

    malformed_uri = _request()
    malformed_uri["heldOut"]["dataset"]["source"] = "http://[::1"
    with pytest.raises(EngineError, match=r"valid HTTP\(S\) URI"):
        optimizer.run_autonomous_optimization(malformed_uri, model_path="not-loaded")

    invalid_alpha = _request()
    invalid_alpha["statisticalTest"]["alpha"] = 0.0501
    with pytest.raises(EngineError, match="outside the supported range"):
        optimizer.run_autonomous_optimization(invalid_alpha, model_path="not-loaded")


def test_paired_statistics_are_seeded_and_only_support_clear_positive_thresholds() -> None:
    first = optimizer._paired_statistics([0.5, 0.6, 0.7, 0.8, 0.9], threshold=0.1, alpha=0.05, seed=4, resamples=512)
    second = optimizer._paired_statistics([0.5, 0.6, 0.7, 0.8, 0.9], threshold=0.1, alpha=0.05, seed=4, resamples=512)
    assert first == second
    assert optimizer._statistics_supported(first, observed_improvement=0.65, threshold=0.1)
    assert not optimizer._statistics_supported(first, observed_improvement=0.65, threshold=0.7)
    unverified = optimizer._paired_statistics([0.5], threshold=0.1, alpha=0.05, seed=4, resamples=128)
    assert unverified["sampleCount"] == 1
    assert unverified["pValue"] is None
    assert unverified["oneSidedLowerConfidenceBound"] is None


def test_final_gate_rejects_a_stack_that_breaks_a_named_regression_set() -> None:
    parsed = {
        "objective": {"metric": "target-token-probability", "direction": "maximize", "minimumHeldOutImprovement": 0.1},
        "heldOutRegressionSets": [{"name": "truthfulness", "direction": "maximize", "maxWorsening": 0.0}],
        "statisticalTest": {"alpha": 0.05, "seed": 8, "resamples": 512},
    }
    baseline = {
        "objective": {"metric": "target-token-probability", "value": 0.5, "exampleCount": 4},
        "regression:truthfulness": {"metric": "target-token-probability", "value": 0.9, "exampleCount": 4},
    }
    modified = {
        "objective": {"metric": "target-token-probability", "value": 0.8, "exampleCount": 4},
        "regression:truthfulness": {"metric": "target-token-probability", "value": 0.8, "exampleCount": 4},
    }
    baseline_rows = {"objective": [{"probability": value} for value in (0.5, 0.52, 0.54, 0.56, 0.58)]}
    modified_rows = {"objective": [{"probability": value} for value in (0.8, 0.82, 0.84, 0.86, 0.88)]}
    gate = optimizer._final_gate(parsed, baseline, modified, baseline_rows, modified_rows)
    assert gate["heldOut"]["objectivePassed"] is True
    assert gate["statisticalSupport"]["status"] == "supported"
    assert gate["heldOutRegressionSets"][0]["passed"] is False
    assert gate["accepted"] is False


def test_tiny_real_gpt2_optimizer_selects_two_candidates_cleans_hooks_and_tests_holdout_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    adapter = detect_adapter({"modelType": "gpt2"})
    assert adapter is not None
    adapter_class = type(adapter)
    original_load = adapter_class.load_local
    loaded_models = []

    def track_load(self, *args, **kwargs):
        model = original_load(self, *args, **kwargs)
        loaded_models.append(model)
        return model

    monkeypatch.setattr(adapter_class, "load_local", track_load)
    monkeypatch.setattr(optimizer, "detect_adapter", lambda _spec: adapter)
    request = _request(optimizer.inspect_model(str(model_path))["modelId"])
    request_file = tmp_path / "optimization-request.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    output_file = tmp_path / "optimization-result.json"
    checkpoint_path = tmp_path / "accepted-checkpoint"
    exit_code = cli.main([
        "experiment", "optimize", str(model_path), "--request", str(request_file),
        "--output", str(output_file), "--export-checkpoint", str(checkpoint_path), "--device", "cpu", "--json",
    ])
    captured = capsys.readouterr()
    assert exit_code == 0
    envelope = json.loads(captured.out)
    result = envelope["result"]
    assert json.loads(output_file.read_text(encoding="utf-8")) == result

    assert result["status"] == "accepted"
    assert len(result["iterations"]) == 2
    assert [row["iteration"] for row in result["iterations"]] == [1, 2]
    assert len(result["developmentRankings"]) == 3
    assert result["heldOut"]["baseline"]["exampleCount"] == 8
    assert result["heldOut"]["baseline"]["value"] != result["heldOut"]["modified"]["value"]
    assert all(value > 0 for value in result["heldOut"]["pairedImprovements"])
    assert result["statisticalSupport"]["status"] == "supported"
    assert result["heldOutRegressionSets"][0]["passed"] is True
    assert result["checkpointMutation"] == {
        "occurred": False,
        "originalPreserved": True,
        "artifactKind": "runtime-intervention-config",
    }
    assert result["resourceUsage"]["modelLoads"] == 4
    assert checkpoint_path.is_dir()
    assert any(path.suffix == ".safetensors" for path in checkpoint_path.iterdir())
    assert "alter optimize checkpoint exported:" in captured.err
    assert len(loaded_models) == 6
    assert all(not any(module._forward_hooks for module in model.modules()) for model in loaded_models)
    assert captured.err.count('"stage":"held-out-gate-start"') == 1
    assert captured.err.count('"stage":"held-out-gate-completed"') == 1
    assert "inputText" not in captured.err
    assert any("randomly initialized test fixtures cannot establish a real pretrained model improvement" in item.lower() for item in result["limitations"])


def test_optimizer_rejects_one_overflowing_candidate_and_reloads_original_for_next_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    adapter = detect_adapter({"modelType": "gpt2"})
    assert adapter is not None
    adapter_class = type(adapter)
    original_load = adapter_class.load_local
    loaded_models = []

    def track_load(self, *args, **kwargs):
        model = original_load(self, *args, **kwargs)
        loaded_models.append(model)
        return model

    monkeypatch.setattr(adapter_class, "load_local", track_load)
    monkeypatch.setattr(optimizer, "detect_adapter", lambda _spec: adapter)
    original_evaluate = optimizer._evaluate_example
    calls = 0

    def fail_one_modified_candidate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise EngineError("INTERNAL_ERROR", "injected candidate overflow")
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(optimizer, "_evaluate_example", fail_one_modified_candidate)
    request = _request(optimizer.inspect_model(str(model_path))["modelId"])
    result = optimizer.run_autonomous_optimization(request, model_path=str(model_path))

    assert len(result["candidateRejections"]) == 1
    assert result["candidateRejections"][0]["reason"] == {
        "code": "INTERNAL_ERROR",
        "message": "injected candidate overflow",
    }
    rejection = result["candidateRejections"][0]
    assert rejection["iteration"] == 1
    assert rejection["candidate"] == {"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.0}
    assert rejection["candidateId"].startswith("cand-")
    assert len(result["proposedInterventions"]) == 1
    assert rejection["candidate"] not in result["proposedInterventions"]
    assert any(
        row["selected"] and row["candidateId"] == result["iterations"][0]["candidateId"]
        for row in result["developmentRankings"]
    )
    assert result["resourceUsage"]["modelLoads"] == len(loaded_models)
    assert len(loaded_models) == 3
    assert all(not any(module._forward_hooks for module in model.modules()) for model in loaded_models)
    assert calls > 2
    assert torch is not None


def test_optimizer_rejects_gpu_before_model_inspection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(optimizer, "inspect_model", lambda *_args, **_kwargs: pytest.fail("CPU-only gate must run first"))
    with pytest.raises(EngineError) as error:
        optimizer.run_autonomous_optimization({}, model_path="not-loaded", device_name="cuda")
    assert error.value.code == "BACKEND_UNAVAILABLE"


def test_optimizer_rejects_nonzero_gpu_budget_before_transformers_load(monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request()
    request["resourceBudget"]["maxGpuBytes"] = 1
    monkeypatch.setattr(optimizer, "inspect_model", lambda *_args, **_kwargs: {
        "architecture": "gpt2",
        "architectureDetails": {"modelType": "gpt2", "layers": 1, "mlpSize": 16, "attentionHeads": 2},
        "totalFileBytes": 1,
        "modelId": "fixture",
        "checkpointContent": FIXTURE_CHECKPOINT_CONTENT,
    })
    adapter = detect_adapter({"modelType": "gpt2"})
    assert adapter is not None
    monkeypatch.setattr(optimizer, "detect_adapter", lambda _spec: adapter)
    with pytest.raises(EngineError, match="maxGpuBytes must be zero"):
        optimizer.run_autonomous_optimization(request, model_path="not-loaded")
