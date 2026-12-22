from __future__ import annotations

from alter_engine.adapters import (
    capabilities_for_architecture,
    normalize_architecture,
    supported_operations,
)


def test_architecture_aliases_are_conservative_and_stable() -> None:
    assert normalize_architecture("gpt2") == "gpt2"
    assert normalize_architecture("GPT2-medium") == "gpt2"
    assert normalize_architecture("pythia-70m") == "gpt-neox"
    assert normalize_architecture("Llama-2") == "llama"
    assert normalize_architecture("Mistral-7B") == "mistral"
    assert normalize_architecture("Qwen2-7B") == "qwen2"
    assert normalize_architecture("Qwen2-MoE") == "qwen2-moe"
    assert normalize_architecture("Mixtral-8x7B") == "mixtral"
    assert normalize_architecture("made-up-model") == "made-up-model"


def test_only_gpt2_advertises_native_experiment_operations() -> None:
    gpt2 = capabilities_for_architecture("gpt2")
    assert gpt2.baseline_inference is True
    assert "attention-head-ablation" in gpt2.interventions
    assert "activation-capture" in supported_operations("gpt2")
    assert gpt2.activation_patching is True
    assert "activation-patching" in supported_operations("gpt2")

    for model_type in ("gpt-neox", "pythia", "llama", "mistral", "qwen2", "mixtral", "qwen2-moe", "unknown-model"):
        capabilities = capabilities_for_architecture(model_type)
        assert capabilities.inspection is True
        assert capabilities.baseline_inference is False
        assert capabilities.interventions == ()
        assert supported_operations(model_type) == ["safetensors-inspection", "tensor-statistics"]

    assert "deterministic GPT-NeoX fixture" in capabilities_for_architecture("gpt-neox").evidence
    assert "deterministic Transformers comparison" in capabilities_for_architecture("llama").evidence
    assert "deterministic Transformers comparison" in capabilities_for_architecture("mistral").evidence
    assert "deterministic Transformers comparison" in capabilities_for_architecture("qwen2").evidence
    assert "no local loader" in capabilities_for_architecture("mixtral").evidence


def test_capability_report_is_json_ready() -> None:
    report = capabilities_for_architecture("gpt2").as_dict()
    assert report["architecture"] == "gpt2"
    assert report["baselineInference"] is True
    assert isinstance(report["limitations"], list)
    assert all(isinstance(item, str) for item in report["limitations"])
