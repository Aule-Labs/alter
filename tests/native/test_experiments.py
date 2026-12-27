from __future__ import annotations

import copy
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from alter_engine import experiments
from alter_engine.errors import EngineError
from alter_engine.experiments import (
    DEFAULT_BUDGET,
    _install_intervention,
    create_artifact,
    run_experiment,
    validate_artifact,
)
from test_safetensors import create_gpt2_model


def basic_spec(model_id: str = "fixture") -> dict:
    return {
        "schemaVersion": "1.0",
        "experimentId": "exp-1",
        "modelId": model_id,
        "backend": "pytorch-cpu",
        "evaluation": {"metric": "target-token-probability", "examples": [{"inputText": "hello", "targetText": " world"}]},
        "interventions": [{"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0}],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }


def create_tiny_gpt2_with_tokenizer(model_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    model_path.mkdir()
    torch.manual_seed(17)
    config = GPT2Config(
        vocab_size=4,
        n_positions=16,
        n_ctx=16,
        n_embd=8,
        n_layer=1,
        n_head=2,
        n_inner=16,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    GPT2LMHeadModel(config).save_pretrained(model_path, safe_serialization=True)

    tokenizer_data = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "tiny": 3}, unk_token="[UNK]"))
    tokenizer_data.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer_data, unk_token="[UNK]").save_pretrained(model_path)


def create_tiny_llama_with_tokenizer(model_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    model_path.mkdir()
    torch.manual_seed(29)
    config = LlamaConfig(
        vocab_size=4,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    LlamaForCausalLM(config).save_pretrained(model_path, safe_serialization=True)

    tokenizer_data = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "tiny": 3}, unk_token="[UNK]"))
    tokenizer_data.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer_data, unk_token="[UNK]").save_pretrained(model_path)


def test_rejects_unsupported_architecture_before_loading_ml_backend(tmp_path: Path) -> None:
    model = tmp_path / "model"
    create_gpt2_model(model)
    (model / "config.json").write_text('{"model_type":"bert"}', encoding="utf-8")

    with pytest.raises(EngineError) as error:
        run_experiment(basic_spec(), model_path=str(model))

    assert error.value.code == "MODEL_ARCHITECTURE_UNSUPPORTED"


def test_rejects_forward_passes_outside_budget(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")
    spec = basic_spec()
    spec["resourceBudget"]["maxForwardPasses"] = 1

    with pytest.raises(EngineError) as error:
        run_experiment(spec, model_path=str(model))

    assert error.value.code == "MEMORY_BUDGET_EXCEEDED"


def test_cancellation_is_checked_before_model_loading(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")
    cancelled = threading.Event()
    cancelled.set()

    with pytest.raises(EngineError) as error:
        run_experiment(basic_spec(), model_path=str(model), cancel_event=cancelled)

    assert error.value.code == "EXPERIMENT_CANCELLED"


def test_run_experiment_checks_deadline_after_the_final_forward(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    clock = {"now": 0.0}
    monkeypatch.setattr(experiments, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    calls = 0

    def slow_final_forward(_model: object, _tokenizer: object, text: str, target_id: int, *_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 2:
            clock["now"] = 0.101
        return {
            "inputText": text,
            "targetTokenId": target_id,
            "targetTokenText": "world",
            "probability": 0.5,
            "topTokenId": target_id,
            "topTokenText": "world",
        }

    monkeypatch.setattr(experiments, "_evaluate_example", slow_final_forward)
    spec = basic_spec("tiny-gpt2")
    spec["resourceBudget"]["maxOperationMs"] = 100
    spec["evaluation"]["examples"] = [{"inputText": "hello", "targetText": "world"}]

    with pytest.raises(EngineError) as error:
        run_experiment(spec, model_path=str(model_path), device_name="cpu")

    assert error.value.code == "EXPERIMENT_TIMEOUT"
    assert calls == 2


def test_activation_patch_checks_final_forward_deadline_and_removes_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    transformers = pytest.importorskip("transformers")
    clock = {"now": 0.0}
    monkeypatch.setattr(experiments, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    loaded_models = []
    original_load = transformers.AutoModelForCausalLM.from_pretrained

    def observe_load(*args: object, **kwargs: object) -> object:
        model = original_load(*args, **kwargs)
        loaded_models.append(model)
        return model

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", observe_load)
    calls = 0

    def slow_final_forward(model: object, _tokenizer: object, _text: str, target_id: int, _device: object, torch: object, encoded: dict[str, object], **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        with torch.inference_mode():  # type: ignore[attr-defined]
            model(**encoded)  # type: ignore[operator]
        if calls == 3:
            clock["now"] = 0.101
        return {
            "targetTokenId": target_id,
            "probability": 0.5,
            "crossEntropy": 0.693,
            "targetLogit": 0.0,
        }

    monkeypatch.setattr(experiments, "_evaluate_example", slow_final_forward)
    spec = {
        "experimentId": "patch-timeout",
        "reference": {"inputText": "hello"},
        "comparison": {"inputText": "hello"},
        "evaluation": {"metric": "target-token-probability", "targetText": "world"},
        "patch": {"layer": 0, "location": "resid_pre", "sourcePositions": [0], "destinationPositions": [0]},
        "resourceBudget": DEFAULT_BUDGET | {"maxOperationMs": 100},
    }

    with pytest.raises(EngineError) as error:
        experiments.run_activation_patch(spec, model_path=str(model_path))

    assert error.value.code == "EXPERIMENT_TIMEOUT"
    assert calls == 3
    assert len(loaded_models) == 1
    assert not loaded_models[0].transformer.h[0]._forward_pre_hooks


def test_activation_patch_enforces_deadline_without_optional_transformers_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    torch = pytest.importorskip("torch")

    class Block(torch.nn.Module):
        def forward(self, value: object) -> tuple[object, None]:
            return value + 1, None  # type: ignore[operator]

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = torch.nn.Module()
            self.transformer.h = torch.nn.ModuleList([Block()])
            self.config = SimpleNamespace(n_embd=3, n_inner=3, vocab_size=3, model_type="gpt2")

        def forward(self, input_ids: object) -> object:
            hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, 3)  # type: ignore[attr-defined]
            hidden = self.transformer.h[0](hidden)[0]
            logits = torch.stack((hidden[..., 0], hidden[..., 1], hidden[..., 2]), dim=-1)
            return SimpleNamespace(logits=logits)

    model = Model()
    tokenizer = SimpleNamespace(decode=lambda ids, **_kwargs: str(ids[0]))
    transformers_stub = ModuleType("transformers")
    transformers_stub.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: model)
    transformers_stub.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)
    monkeypatch.setattr(experiments, "inspect_model", lambda *_args, **_kwargs: {
        "architecture": "gpt2", "totalFileBytes": 100, "modelId": "synthetic-test-fixture",
    })
    monkeypatch.setattr(experiments, "_resolve_target", lambda *_args, **_kwargs: (1, None))
    monkeypatch.setattr(experiments, "_tokenize_example", lambda _tokenizer, text, *_args, **_kwargs: {
        "input_ids": torch.tensor([[1, 2] if text == "reference" else [2, 1]], dtype=torch.long),
    })
    clock = {"now": 0.0}
    monkeypatch.setattr(experiments, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    original_evaluate = experiments._evaluate_example
    calls = 0
    rows = []

    def delayed_final_forward(*args: object, **kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        result = original_evaluate(*args, **kwargs)  # type: ignore[arg-type]
        rows.append(result)
        if calls == 3:
            clock["now"] = 0.101
        return result

    monkeypatch.setattr(experiments, "_evaluate_example", delayed_final_forward)
    spec = {
        "experimentId": "synthetic-patch-timeout",
        "reference": {"inputText": "reference"},
        "comparison": {"inputText": "comparison"},
        "evaluation": {"metric": "target-token-probability", "targetTokenId": 1},
        "patch": {"layer": 0, "location": "resid_pre", "sourcePositions": [1, 0], "destinationPositions": [0, 1]},
        "resourceBudget": DEFAULT_BUDGET | {"maxOperationMs": 100},
    }

    with pytest.raises(EngineError) as error:
        experiments.run_activation_patch(spec, model_path="synthetic-test-fixture")

    assert error.value.code == "EXPERIMENT_TIMEOUT"
    assert calls == 3
    assert rows[2]["probability"] == pytest.approx(rows[1]["probability"])
    assert not model.transformer.h[0]._forward_pre_hooks


def test_scan_checks_deadline_after_each_experiment_run(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr(experiments, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    monkeypatch.setattr(experiments, "inspect_model", lambda *_args, **_kwargs: {
        "architecture": "gpt2",
        "architectureDetails": {"modelType": "gpt2"},
    })

    def over_deadline_run(*_args: object, **_kwargs: object) -> dict[str, object]:
        clock["now"] = 0.101
        return {
            "baseline": {"value": 0.5},
            "modified": {"value": 0.4},
            "elapsedMs": 1.0,
            "metrics": {"deltaMean": -0.1},
        }

    monkeypatch.setattr(experiments, "run_experiment", over_deadline_run)
    request = {
        "schemaVersion": "1.0",
        "experimentId": "scan-1",
        "modelId": "fixture",
        "evaluation": {"metric": "target-token-probability", "examples": [{"inputText": "hello", "targetTokenId": 1}]},
        "candidates": [{"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0}],
        "resourceBudget": DEFAULT_BUDGET | {"maxOperationMs": 100},
    }

    with pytest.raises(EngineError) as error:
        experiments.scan_components(request, model_path="unused-local-model")

    assert error.value.code == "EXPERIMENT_TIMEOUT"


def test_scan_relative_change_uses_absolute_baseline_for_negative_objective(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments, "inspect_model", lambda *_args, **_kwargs: {
        "architecture": "gpt2",
        "architectureDetails": {"modelType": "gpt2"},
    })
    monkeypatch.setattr(experiments, "run_experiment", lambda *_args, **_kwargs: {
        "baseline": {"value": -2.0},
        "modified": {"value": -1.0},
        "elapsedMs": 1.0,
        "metrics": {"deltaMean": 1.0},
    })
    request = {
        "schemaVersion": "1.0",
        "experimentId": "scan-2",
        "modelId": "fixture",
        "evaluation": {"metric": "logit-difference", "negativeTokenId": 3, "examples": [{"inputText": "hello", "targetTokenId": 1}]},
        "candidates": [{"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0}],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }

    result = experiments.scan_components(request, model_path="unused-local-model")

    assert result["rankedCandidates"][0]["relativeChange"] == 0.5


def test_dataset_experiment_retains_failures_and_computes_deterministic_aggregates(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(spec: dict, **_kwargs: object) -> dict:
        prompt = spec["evaluation"]["examples"][0]["inputText"]
        if prompt == "bad":
            raise EngineError("INVALID_REQUEST", "invalid target")
        baseline = 1.0 if prompt == "one" else 3.0
        return {"baseline": {"value": baseline}, "modified": {"value": baseline + 0.5}, "elapsedMs": 2.0}

    monkeypatch.setattr(experiments, "run_experiment", fake_run)
    request = {
        "schemaVersion": "1.0",
        "experimentId": "dataset-1",
        "modelId": "fixture",
        "evaluation": {"metric": "logit-difference", "bootstrapSamples": 25, "seed": 17},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [
            {"id": "a", "prompt": "one", "target": " Alice", "alternative": " Bob"},
            {"id": "bad-row", "prompt": "bad", "target": " Alice", "alternative": " Bob"},
            {"id": "b", "prompt": "three", "target": " Alice", "alternative": " Bob"},
        ],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }

    result = experiments.run_dataset_experiment(request, model_path="unused-local-model")

    assert result["status"] == "partial"
    assert result["completedCount"] == 2
    assert result["failedCount"] == 1
    assert result["failedExamples"][0]["id"] == "bad-row"
    assert result["aggregate"]["deltaMean"] == 0.5
    assert result["aggregate"]["deltaMedian"] == 0.5
    assert result["aggregate"]["bootstrap95Ci"]["samples"] == 25


def test_dataset_experiment_rejects_duplicate_or_ambiguous_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments, "run_experiment", lambda *_args, **_kwargs: pytest.fail("duplicate ids must fail before execution"))
    request = {
        "experimentId": "dataset-duplicate",
        "evaluation": {"metric": "target-token-probability"},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [
            {"id": "1", "prompt": "first", "target": "one"},
            {"prompt": "second", "target": "two"},
        ],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }

    with pytest.raises(EngineError) as duplicate:
        experiments.run_dataset_experiment(request, model_path="unused-local-model")
    assert duplicate.value.code == "INVALID_REQUEST"

    request["dataset"] = [{"id": "", "prompt": "first", "target": "one"}]
    with pytest.raises(EngineError) as invalid_id:
        experiments.run_dataset_experiment(request, model_path="unused-local-model")
    assert invalid_id.value.code == "INVALID_REQUEST"


def test_dataset_experiment_rejects_timeout_after_final_child_run(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr(experiments, "time", SimpleNamespace(monotonic=lambda: clock["now"]))

    def over_deadline_run(spec: dict, **_kwargs: object) -> dict:
        assert spec["resourceBudget"]["maxOperationMs"] == 100
        clock["now"] = 0.101
        return {"baseline": {"value": 0.5}, "modified": {"value": 0.4}, "elapsedMs": 1.0}

    monkeypatch.setattr(experiments, "run_experiment", over_deadline_run)
    request = {
        "experimentId": "dataset-timeout",
        "evaluation": {"metric": "target-token-probability"},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [{"id": "row", "prompt": "hello", "target": "world"}],
        "resourceBudget": DEFAULT_BUDGET | {"maxOperationMs": 100},
    }

    with pytest.raises(EngineError) as error:
        experiments.run_dataset_experiment(request, model_path="unused-local-model")
    assert error.value.code == "EXPERIMENT_TIMEOUT"


def test_dataset_child_runs_receive_only_remaining_operation_time(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr(experiments, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    child_budgets: list[int] = []

    def fake_run(spec: dict, **_kwargs: object) -> dict:
        child_budgets.append(spec["resourceBudget"]["maxOperationMs"])
        if len(child_budgets) == 1:
            clock["now"] = 0.025
        return {"baseline": {"value": 0.5}, "modified": {"value": 0.4}, "elapsedMs": 1.0}

    monkeypatch.setattr(experiments, "run_experiment", fake_run)
    request = {
        "experimentId": "dataset-remaining-time",
        "evaluation": {"metric": "target-token-probability"},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [
            {"id": "first", "prompt": "hello", "target": "world"},
            {"id": "second", "prompt": "hello again", "target": "world"},
        ],
        "resourceBudget": DEFAULT_BUDGET | {"maxOperationMs": 100},
    }

    result = experiments.run_dataset_experiment(request, model_path="unused-local-model")

    assert result["status"] == "completed"
    assert child_budgets == [100, 75]


def test_dataset_metadata_must_be_an_object_and_is_not_silently_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments, "run_experiment", lambda *_args, **_kwargs: pytest.fail("invalid metadata must be retained as a row failure"))
    request = {
        "experimentId": "dataset-metadata",
        "evaluation": {"metric": "target-token-probability"},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [{"id": "row", "prompt": "hello", "target": "world", "metadata": "invalid"}],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }
    result = experiments.run_dataset_experiment(request, model_path="unused-local-model")
    assert result["status"] == "failed"
    assert result["failedExamples"][0]["id"] == "row"


@pytest.mark.parametrize("seed", [-(1 << 53) + 1, (1 << 53) - 1])
def test_dataset_bootstrap_accepts_safe_integer_seed_boundaries(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    monkeypatch.setattr(experiments, "run_experiment", lambda *_args, **_kwargs: {
        "baseline": {"value": 0.5}, "modified": {"value": 0.75}, "elapsedMs": 1.0,
    })
    request = {
        "experimentId": "dataset-safe-seed",
        "evaluation": {"metric": "target-token-probability", "bootstrapSamples": 5, "seed": seed},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [{"id": "row", "prompt": "hello", "target": "world"}],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }

    result = experiments.run_dataset_experiment(request, model_path="unused-local-model")

    assert result["aggregate"]["bootstrap95Ci"]["seed"] == seed


@pytest.mark.parametrize("seed", [-(1 << 53), 1 << 53])
def test_dataset_rejects_seed_outside_safe_integer_range(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    monkeypatch.setattr(experiments, "run_experiment", lambda *_args, **_kwargs: pytest.fail("unsafe seed must fail before execution"))
    request = {
        "experimentId": "dataset-unsafe-seed",
        "evaluation": {"metric": "target-token-probability", "seed": seed},
        "intervention": {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        "dataset": [{"id": "row", "prompt": "hello", "target": "world"}],
        "resourceBudget": DEFAULT_BUDGET.copy(),
    }

    with pytest.raises(EngineError) as error:
        experiments.run_dataset_experiment(request, model_path="unused-local-model")
    assert error.value.code == "INVALID_REQUEST"


def test_artifact_uses_shared_contract_shape(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")
    spec = basic_spec()
    result = {
        "schemaVersion": "1.0", "experimentId": "exp-1", "status": "completed",
        "baseline": {"metric": "target-token-probability", "value": 0.4, "examples": [{
            "inputText": "hello", "targetTokenId": 1, "targetTokenText": " world", "probability": 0.4, "topTokenId": 2,
        }]},
        "modified": {"metric": "target-token-probability", "value": 0.2, "examples": [{
            "inputText": "hello", "targetTokenId": 1, "targetTokenText": " world", "probability": 0.2, "topTokenId": 3,
        }]},
        "metrics": {"deltaMean": -0.2}, "evidence": "measured", "warnings": [], "limitations": [], "elapsedMs": 2.0,
        "captures": [{
            "layer": 0, "component": "mlp",
            "baseline": [{"shape": [1, 4, 8], "dtype": "float32", "mean": 0.25, "std": 0.5, "min": -1, "max": 2, "l2Norm": 3.25}],
            "modified": [{"shape": [1, 4, 8], "dtype": "float32", "mean": 0.2, "std": 0.4, "min": -0.8, "max": 1.8, "l2Norm": 2.75}],
        }],
    }

    artifact = create_artifact(spec, result, model_path=str(model))
    validate_artifact(artifact)

    assert artifact["artifactId"] == "exp-1.alter"
    assert artifact["model"]["modelId"] == "fixture"
    assert artifact["backend"] == "pytorch-cpu"
    assert artifact["resourceUsage"]["forwardPasses"] == 2
    assert "resourceBudget" in artifact

    invalid_mutations = [
        lambda item: item.update(schemaVersion="2.0"),
        lambda item: item.update(createdAt="yesterday"),
        lambda item: item["result"]["baseline"]["examples"][0].update(probability=1.01),
        lambda item: item["resourceBudget"].pop("maxCpuBytes"),
        lambda item: item["result"]["metrics"].update(deltaMean=math.nan),
        lambda item: item["result"]["metrics"].update(deltaMean=-0.1),
        lambda item: item["result"]["baseline"].update(value=0.7),
        lambda item: item.update(artifactId="other-experiment.alter"),
    ]
    for mutate in invalid_mutations:
        invalid_artifact = copy.deepcopy(artifact)
        mutate(invalid_artifact)
        with pytest.raises(EngineError) as error:
            validate_artifact(invalid_artifact)
        assert error.value.code == "INVALID_REQUEST"

    artifact["result"]["captures"][0]["baseline"][0]["l2Norm"] = -1
    with pytest.raises(EngineError) as error:
        validate_artifact(artifact)
    assert error.value.code == "INVALID_REQUEST"


def test_artifact_import_rejects_incomplete_result() -> None:
    with pytest.raises(EngineError) as error:
        validate_artifact({"schemaVersion": "1.0"})

    assert error.value.code == "INVALID_REQUEST"


def test_mlp_channel_ablation_zeros_only_selected_channel_and_position() -> None:
    torch = pytest.importorskip("torch")
    mlp = torch.nn.Identity()
    mlp.c_fc = torch.nn.Identity()
    attn = torch.nn.Identity()
    attn.c_attn = torch.nn.Identity()
    model = SimpleNamespace(
        transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp, attn=attn)]),
        config=SimpleNamespace(n_embd=4, n_head=2),
    )
    source = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])

    hooks = _install_intervention(model, {
        "kind": "mlp-channel-ablation", "layer": 0, "neuron": 1, "tokenPositions": [1],
    }, torch)
    try:
        altered = mlp.c_fc(source)
    finally:
        for hook in hooks:
            hook.remove()

    assert torch.equal(altered, torch.tensor([[[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]]]))
    assert torch.equal(mlp.c_fc(source), source)


def test_attention_head_ablation_zeros_only_the_selected_value_projection() -> None:
    torch = pytest.importorskip("torch")
    mlp = torch.nn.Identity()
    mlp.c_fc = torch.nn.Identity()
    attn = torch.nn.Identity()
    attn.c_attn = torch.nn.Identity()
    model = SimpleNamespace(
        transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp, attn=attn)]),
        config=SimpleNamespace(n_embd=4, n_head=2),
    )
    source = torch.arange(12, dtype=torch.float32).reshape(1, 1, 12)

    hooks = _install_intervention(model, {"kind": "attention-head-ablation", "layer": 0, "head": 1}, torch)
    try:
        altered = attn.c_attn(source)
    finally:
        for hook in hooks:
            hook.remove()

    expected = source.clone()
    expected[..., 10:12] = 0
    assert torch.equal(altered, expected)


def test_component_scaling_applies_only_to_selected_token_positions() -> None:
    torch = pytest.importorskip("torch")
    mlp = torch.nn.Identity()
    mlp.c_fc = torch.nn.Identity()
    attn = torch.nn.Identity()
    attn.c_attn = torch.nn.Identity()
    model = SimpleNamespace(transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp, attn=attn)]))
    source = torch.ones((1, 2, 3), dtype=torch.float32)

    hooks = _install_intervention(model, {
        "kind": "activation-scaling", "layer": 0, "component": "mlp", "scale": 2, "tokenPositions": [1],
    }, torch)
    try:
        altered = mlp(source)
    finally:
        for hook in hooks:
            hook.remove()

    assert torch.equal(altered, torch.tensor([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]]))


def test_activation_scaling_by_one_is_a_noop_for_a_real_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    spec = basic_spec("tiny-gpt2")
    spec["interventions"] = [{"kind": "activation-scaling", "layer": 0, "component": "mlp", "scale": 1}]
    spec["evaluation"]["examples"] = [{"inputText": "hello", "targetText": "world"}]

    result = run_experiment(spec, model_path=str(model_path), device_name="cpu")

    assert math.isclose(result["baseline"]["value"], result["modified"]["value"], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(result["metrics"]["deltaMean"], 0.0, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(result["metrics"]["meanProbabilityDelta"], 0.0, rel_tol=0, abs_tol=1e-12)


def test_attention_head_rejects_an_out_of_range_component() -> None:
    torch = pytest.importorskip("torch")
    mlp = torch.nn.Identity()
    mlp.c_fc = torch.nn.Identity()
    attn = torch.nn.Identity()
    attn.c_attn = torch.nn.Identity()
    model = SimpleNamespace(
        transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp, attn=attn)]),
        config=SimpleNamespace(n_embd=4, n_head=2),
    )

    with pytest.raises(EngineError, match="outside the model configuration"):
        _install_intervention(model, {"kind": "attention-head-ablation", "layer": 0, "head": 2}, torch)


def test_native_metrics_match_an_independent_huggingface_forward(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True)
    model.eval()
    text = "hello"
    target_id = int(tokenizer.encode("world", add_special_tokens=False)[0])
    negative_id = int(tokenizer.encode("tiny", add_special_tokens=False)[0])
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        logits = model(**encoded).logits[0, -1].float()
        probabilities = torch.softmax(logits, dim=-1)
        log_probabilities = torch.log_softmax(logits, dim=-1)

    spec = basic_spec("tiny-gpt2")
    spec["interventions"] = [{"kind": "activation-scaling", "layer": 0, "component": "mlp", "scale": 1}]
    spec["evaluation"] = {
        "metric": "logit-difference",
        "negativeTokenId": negative_id,
        "examples": [{"inputText": text, "targetTokenId": target_id}],
    }
    result = run_experiment(spec, model_path=str(model_path), device_name="cpu")
    example = result["baseline"]["examples"][0]

    assert math.isclose(example["targetLogit"], float(logits[target_id]), rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(example["probability"], float(probabilities[target_id]), rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(example["crossEntropy"], float(-log_probabilities[target_id]), rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(example["negativeLogit"], float(logits[negative_id]), rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(example["logitDifference"], float(logits[target_id] - logits[negative_id]), rel_tol=1e-6, abs_tol=1e-7)


def test_tiny_local_gpt2_runs_all_supported_interventions_and_captures(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)

    interventions = [
        {"kind": "mlp-channel-ablation", "layer": 0, "neuron": 0},
        {"kind": "attention-head-ablation", "layer": 0, "head": 0},
        {"kind": "layer-contribution-ablation", "layer": 0, "component": "mlp"},
        {"kind": "activation-scaling", "layer": 0, "component": "attn", "scale": 0.5},
    ]
    deltas = []
    for index, intervention in enumerate(interventions):
        spec = basic_spec("tiny-gpt2")
        spec["experimentId"] = f"tiny-{index}"
        spec["evaluation"]["examples"] = [{"inputText": "hello", "targetText": "world"}]
        spec["interventions"] = [intervention]
        if index == 0:
            spec["captures"] = [{"layer": 0, "component": "mlp"}]

        result = run_experiment(spec, model_path=str(model_path), device_name="cpu")
        baseline = result["baseline"]["value"]
        modified = result["modified"]["value"]
        assert math.isfinite(baseline) and 0 <= baseline <= 1
        assert math.isfinite(modified) and 0 <= modified <= 1
        deltas.append(result["metrics"]["deltaMean"])
        if index == 0:
            assert len(result["captures"]) == 1
            assert result["captures"][0]["baseline"][0]["shape"] == [1, 1, 8]
            artifact = create_artifact(spec, result, model_path=str(model_path))
            validate_artifact(artifact)

    assert all(abs(delta) > 1e-12 for delta in deltas)


def test_tiny_local_llama_runs_a_real_intervention_and_removes_its_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model_path = tmp_path / "tiny-llama"
    create_tiny_llama_with_tokenizer(model_path)

    loaded_models = []
    original_load = transformers.AutoModelForCausalLM.from_pretrained

    def observe_load(_cls: object, *args: object, **kwargs: object) -> object:
        model = original_load(*args, **kwargs)
        loaded_models.append(model)
        return model

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(observe_load))
    spec = basic_spec("tiny-llama")
    spec["interventions"] = [{"kind": "activation-scaling", "layer": 0, "component": "mlp", "scale": 0}]

    result = run_experiment(spec, model_path=str(model_path), device_name="cpu")

    assert result["status"] == "completed"
    assert result["baseline"]["value"] != result["modified"]["value"]
    assert abs(result["metrics"]["deltaMean"]) > 1e-12
    assert "pretrained-checkpoint parity and model-quality improvements are unverified" in result["limitations"][-1]
    assert len(loaded_models) == 1
    assert loaded_models[0].config.model_type == "llama"
    assert not loaded_models[0].model.layers[0].mlp._forward_hooks


def test_llama_rejects_unverified_operations_and_capture_before_loading(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    model_path = tmp_path / "tiny-llama"
    create_tiny_llama_with_tokenizer(model_path)

    spec = basic_spec("tiny-llama")
    spec["interventions"] = [{"kind": "attention-head-ablation", "layer": 0, "head": 0}]
    with pytest.raises(EngineError) as error:
        run_experiment(spec, model_path=str(model_path), device_name="cpu")
    assert error.value.code == "OPERATION_UNSUPPORTED"

    spec["interventions"] = [{"kind": "activation-scaling", "layer": 0, "component": "mlp", "scale": 1}]
    spec["captures"] = [{"layer": 0, "component": "mlp"}]
    with pytest.raises(EngineError) as error:
        run_experiment(spec, model_path=str(model_path), device_name="cpu")
    assert error.value.code == "OPERATION_UNSUPPORTED"


def test_unverified_mistral_family_remains_rejected_before_execution(tmp_path: Path) -> None:
    model_path = create_gpt2_model(tmp_path / "unverified-mistral")
    config_path = model_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["model_type"] = "mistral"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(EngineError) as error:
        run_experiment(basic_spec("unverified-mistral"), model_path=str(model_path))

    assert error.value.code == "MODEL_ARCHITECTURE_UNSUPPORTED"


def test_weight_mask_is_temporary_and_changes_the_forward_result() -> None:
    torch = pytest.importorskip("torch")

    class FixtureModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = torch.nn.Module()
            block = torch.nn.Module()
            block.mlp = torch.nn.Module()
            block.mlp.c_fc = torch.nn.Linear(2, 1, bias=False)
            block.mlp.c_fc.weight.data.copy_(torch.tensor([[0.5, 0.5]]))
            self.transformer.h = torch.nn.ModuleList([block])

    model = FixtureModel()
    weight = model.transformer.h[0].mlp.c_fc.weight
    original = weight.detach().clone()
    source = torch.tensor([[1.0, 1.0]])
    original_output = model.transformer.h[0].mlp.c_fc(source)

    handles = _install_intervention(model, {
        "kind": "weight-masking", "tensorName": "h.0.mlp.c_fc.weight", "flatIndex": 0,
    }, torch)
    try:
        masked_output = model.transformer.h[0].mlp.c_fc(source)
        assert torch.equal(weight.view(-1), torch.tensor([0.0, 0.5]))
        assert torch.equal(masked_output, torch.tensor([[0.5]]))
        assert not torch.equal(masked_output, original_output)
    finally:
        for handle in handles:
            handle.remove()

    assert torch.equal(weight, original)


def test_weight_mask_restores_after_a_modified_forward_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, GPT2LMHeadModel

    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path, local_files_only=True)
    weight = model.transformer.h[0].mlp.c_fc.weight
    flat_index = int(torch.nonzero(weight.view(-1), as_tuple=False)[0].item())
    original = weight.detach().clone()
    actual_evaluate = experiments._evaluate_example
    calls = 0

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *_args, **_kwargs: model)

    def fail_on_modified(*args: object, **kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 2:
            assert weight.view(-1)[flat_index].item() == 0
            raise RuntimeError("injected modified-forward failure")
        return actual_evaluate(*args, **kwargs)

    monkeypatch.setattr(experiments, "_evaluate_example", fail_on_modified)
    spec = basic_spec("tiny-gpt2")
    spec["interventions"] = [{
        "kind": "weight-masking", "tensorName": "h.0.mlp.c_fc.weight", "flatIndex": flat_index,
    }]

    with pytest.raises(RuntimeError, match="injected modified-forward failure"):
        run_experiment(spec, model_path=str(model_path), device_name="cpu")

    assert torch.equal(weight, original)


@pytest.mark.parametrize("metric", ["target-token-probability", "logit-difference", "cross-entropy", "perplexity"])
def test_native_evaluation_metrics_are_consistent_and_artifact_valid(metric: str, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    spec = basic_spec("tiny-gpt2")
    spec["evaluation"]["metric"] = metric
    if metric == "logit-difference":
        spec["evaluation"]["negativeTokenText"] = "tiny"

    result = run_experiment(spec, model_path=str(model_path), device_name="cpu")
    baseline = result["baseline"]
    example = baseline["examples"][0]
    assert baseline["metric"] == metric
    assert math.isfinite(baseline["value"])
    assert math.isclose(example["crossEntropy"], -math.log(example["probability"]), rel_tol=1e-5)
    if metric == "target-token-probability":
        assert math.isclose(baseline["value"], example["probability"], rel_tol=1e-6)
    elif metric == "cross-entropy":
        assert math.isclose(baseline["value"], example["crossEntropy"], rel_tol=1e-6)
    elif metric == "perplexity":
        assert math.isclose(baseline["value"], math.exp(example["crossEntropy"]), rel_tol=1e-6)
    else:
        assert example["negativeTokenId"] != example["targetTokenId"]
        assert math.isclose(example["logitDifference"], example["targetLogit"] - example["negativeLogit"], rel_tol=1e-6)
        assert math.isclose(baseline["value"], example["logitDifference"], rel_tol=1e-6)

    artifact = create_artifact(spec, result, model_path=str(model_path))
    if metric == "logit-difference":
        artifact["result"]["baseline"]["examples"][0]["negativeTokenText"] = "tiny"
    validate_artifact(artifact)


def test_metric_rejects_multitoken_negative_and_omits_relative_change_near_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    model_path = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model_path)
    spec = basic_spec("tiny-gpt2")
    spec["evaluation"]["metric"] = "logit-difference"
    spec["evaluation"]["negativeTokenText"] = "hello world"

    with pytest.raises(EngineError) as error:
        run_experiment(spec, model_path=str(model_path), device_name="cpu")
    assert error.value.code == "INVALID_REQUEST"

    spec["evaluation"]["negativeTokenText"] = "tiny"
    calls = 0

    def controlled_logits(_model: object, _tokenizer: object, text: str, target_id: int, *_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        difference = 0.0 if calls == 1 else 0.5
        probability = 0.5 if calls == 1 else 0.7
        return {
            "inputText": text,
            "targetTokenId": target_id,
            "targetTokenText": "world",
            "probability": probability,
            "topTokenId": target_id,
            "topTokenText": "world",
            "targetLogit": difference,
            "negativeTokenId": 3,
            "negativeLogit": 0.0,
            "logitDifference": difference,
            "crossEntropy": -math.log(probability),
        }

    monkeypatch.setattr(experiments, "_evaluate_example", controlled_logits)
    result = run_experiment(spec, model_path=str(model_path), device_name="cpu")
    assert result["baseline"]["value"] == 0.0
    assert result["modified"]["value"] == 0.5
    assert "relativeChange" not in result["metrics"]
    assert any("relativeChange was omitted" in warning for warning in result["warnings"])
