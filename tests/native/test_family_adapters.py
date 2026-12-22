from __future__ import annotations

from pathlib import Path

import pytest
from alter_engine.errors import EngineError
from alter_engine.family_adapters import (
    CANONICAL_HOOK_NAMES,
    GPT2_ADAPTER,
    GPT_NEOX_ADAPTER,
    LLAMA_ADAPTER,
    MISTRAL_ADAPTER,
    QWEN2_ADAPTER,
    adapter_status_report,
    detect_adapter,
)


def test_gpt2_adapter_detects_typed_and_serialized_model_specs() -> None:
    spec = {"familyId": "gpt2", "modelType": "gpt2"}
    assert GPT2_ADAPTER.detect(spec) is True
    assert detect_adapter(spec) is GPT2_ADAPTER
    assert GPT2_ADAPTER.detect({"familyId": "llama", "modelType": "llama"}) is False
    assert detect_adapter({"familyId": "llama", "modelType": "llama"}) is LLAMA_ADAPTER


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"familyId": "llama", "modelType": "llama"}, LLAMA_ADAPTER),
        ({"familyId": "mistral", "modelType": "mistral"}, MISTRAL_ADAPTER),
        ({"familyId": "qwen2", "modelType": "qwen2"}, QWEN2_ADAPTER),
        ({"familyId": "gpt_neox", "modelType": "gpt_neox"}, GPT_NEOX_ADAPTER),
        ({"familyId": "pythia", "modelType": "gpt_neox"}, GPT_NEOX_ADAPTER),
    ],
)
def test_supported_family_specs_resolve_to_one_explicit_adapter(spec: dict[str, str], expected: object) -> None:
    assert detect_adapter(spec) is expected


def test_gpt2_adapter_declares_every_canonical_hook_once() -> None:
    names = tuple(binding.name for binding in GPT2_ADAPTER.hook_bindings)
    assert names == CANONICAL_HOOK_NAMES
    assert len(set(names)) == len(names)


def test_adapter_registry_separates_fixture_parity_from_pretrained_and_intervention_support() -> None:
    rows = {row["familyId"]: row for row in adapter_status_report()}
    assert set(rows) == {"gpt2", "llama", "mistral", "qwen2", "gpt_neox"}
    assert all(row["evidenceLevel"] == "deterministic-transformers-fixture" for row in rows.values())
    assert all(row["pretrainedCheckpointVerified"] is False for row in rows.values())
    assert rows["gpt2"]["interventionsVerified"] is True
    assert all(rows[family]["interventionsVerified"] is False for family in rows if family != "gpt2")


@pytest.mark.parametrize(
    ("config_name", "adapter", "config_values"),
    [
        ("LlamaConfig", LLAMA_ADAPTER, {"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 16}),
        ("MistralConfig", MISTRAL_ADAPTER, {"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 16, "sliding_window": 8}),
        ("Qwen2Config", QWEN2_ADAPTER, {"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "max_position_embeddings": 16}),
        ("GPTNeoXConfig", GPT_NEOX_ADAPTER, {"vocab_size": 16, "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 16}),
    ],
)
def test_family_loader_and_canonical_hooks_match_transformers_reference(
    tmp_path: Path,
    config_name: str,
    adapter: object,
    config_values: dict[str, object],
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config_type = getattr(transformers, config_name)
    model_path = tmp_path / config_name.removesuffix("Config").lower()
    model_path.mkdir()
    torch.manual_seed(173)
    config = config_type(**config_values)
    config._attn_implementation = "eager"
    reference = transformers.AutoModelForCausalLM.from_config(config).eval()
    reference.save_pretrained(model_path, safe_serialization=True)

    candidate = adapter.load_local(model_path, device="cpu")
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    result = adapter.verify_pair(reference, candidate, input_ids, top_k=5, absolute_tolerance=1e-6)

    assert result.passed is True
    assert result.family_id == adapter.family_id
    assert result.model_type == config.model_type
    assert result.max_abs_logit_difference == 0.0
    assert result.top_k_agreement == 1.0
    assert tuple(binding.name for binding in adapter.hook_bindings) == CANONICAL_HOOK_NAMES
    assert all(error == 0.0 for error in result.hook_max_abs_differences.values())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in reference.modules())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in candidate.modules())


def test_gpt2_local_loader_and_canonical_hooks_match_reference(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    model_path = tmp_path / "tiny-gpt2"
    model_path.mkdir()
    torch.manual_seed(17)
    config = GPT2Config(
        vocab_size=16,
        n_positions=16,
        n_ctx=16,
        n_embd=8,
        n_layer=2,
        n_head=2,
        n_inner=16,
    )
    config._attn_implementation = "eager"
    reference = GPT2LMHeadModel(config).eval()
    reference.save_pretrained(model_path, safe_serialization=True)

    candidate = GPT2_ADAPTER.load_local(model_path, device="cpu")
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    result = GPT2_ADAPTER.verify_pair(reference, candidate, input_ids, top_k=5, absolute_tolerance=1e-6)

    assert result.passed is True
    assert result.family_id == "gpt2"
    assert result.model_type == "gpt2"
    assert result.max_abs_logit_difference == 0.0
    assert result.top_k_agreement == 1.0
    assert set(result.hook_max_abs_differences) == {
        "embed",
        "resid_pre:0",
        "resid_pre:1",
        "attn_in:0",
        "attn_in:1",
        "attn_out:0",
        "attn_out:1",
        "attn_pattern:0",
        "attn_pattern:1",
        "mlp_in:0",
        "mlp_in:1",
        "mlp_out:0",
        "mlp_out:1",
        "resid_post:0",
        "resid_post:1",
        "ln_final",
        "logits",
    }
    assert all(error == 0.0 for error in result.hook_max_abs_differences.values())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in reference.modules())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in candidate.modules())


def test_family_loader_enforces_local_model_size_limit(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    model_path = tmp_path / "tiny-gpt2"
    model_path.mkdir()
    GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=16, n_ctx=16, n_embd=8, n_layer=1, n_head=2)).save_pretrained(
        model_path,
        safe_serialization=True,
    )
    with pytest.raises(EngineError) as over_limit:
        GPT2_ADAPTER.load_local(model_path, max_model_bytes=1)
    assert over_limit.value.code == "MODEL_TOO_LARGE"


def test_family_loader_rejects_remote_url_before_transformers_loading() -> None:
    with pytest.raises(EngineError) as remote:
        GPT2_ADAPTER.load_local("https://example.com/model")
    assert remote.value.code == "INVALID_REQUEST"
