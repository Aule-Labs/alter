from __future__ import annotations

import json
import math

import pytest
from alter_engine.memory_estimator import estimate_model_memory
from alter_engine.model_spec import (
    CANONICAL_HOOK_NAMES,
    HOOK_DEFINITIONS,
    ModelReport,
    ModelSpec,
    deserialize_canonical_hook_manifest,
    deserialize_model_spec,
    model_spec_from_config,
    serialize_canonical_hook_manifest,
    serialize_model_spec,
)


def llama_spec(*, kv_heads: int = 32) -> ModelSpec:
    return model_spec_from_config(
        {
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": kv_heads,
            "head_dim": 128,
            "intermediate_size": 11008,
            "vocab_size": 32000,
            "max_position_embeddings": 4096,
            "torch_dtype": "float16",
        },
        "c" * 64,
    )


def test_model_spec_and_canonical_hooks_round_trip_with_versions() -> None:
    spec = model_spec_from_config(
        {
            "model_type": "gpt2",
            "n_layer": 12,
            "n_embd": 768,
            "n_head": 12,
            "n_inner": 3072,
            "vocab_size": 50257,
            "n_positions": 1024,
            "torch_dtype": "float32",
            "tie_word_embeddings": True,
        },
        "a" * 64,
    )
    encoded = serialize_model_spec(spec)
    assert json.loads(encoded)["schemaVersion"] == "1.0"
    assert deserialize_model_spec(encoded) == spec
    assert spec.family_id == "gpt2"
    assert spec.num_kv_heads == 12
    assert spec.head_dim == 64

    hook_json = serialize_canonical_hook_manifest()
    hook_manifest = deserialize_canonical_hook_manifest(hook_json)
    assert hook_manifest["schemaVersion"] == "1.0"
    assert tuple(item["name"] for item in hook_manifest["hooks"]) == CANONICAL_HOOK_NAMES
    assert hook_manifest["hooks"] == list(HOOK_DEFINITIONS)
    embed_hook = hook_manifest["hooks"][0]
    assert embed_hook["stage"] == "at the input to the first transformer layer; positional information may be combined with the token embedding or encoded in attention"
    assert embed_hook["description"] == "Embedding stream entering the first transformer layer."


def test_unknown_config_family_is_safe_and_preserves_raw_type() -> None:
    spec = model_spec_from_config({"model_type": "future-architecture", "hidden_size": 64}, "b" * 64)
    assert spec.family_id == "unknown"
    assert spec.model_type == "future-architecture"
    assert deserialize_model_spec(serialize_model_spec(spec)).family_id == "unknown"


def test_model_report_serializes_spec_and_digests() -> None:
    report = ModelReport(
        spec=llama_spec(),
        layer_count=32,
        attention_layout={"queryHeads": 32, "kvHeads": 32, "headDim": 128},
        parameter_count=2,
        parameter_count_confidence="estimate",
        tensor_count=1,
        bytes_by_dtype={"F16": 4},
        tensor_bytes=4,
        tensor_bytes_confidence="exact",
        files=[{"name": "config.json", "scope": "config", "sha256": "d" * 64}],
        support_status="not-yet-supported",
        warnings=["architecture adapter is not registered"],
    )
    value = report.to_dict()
    assert value["schemaVersion"] == "1.0"
    assert value["spec"]["familyId"] == "llama"
    assert value["files"][0]["scope"] == "config"
    assert value["attentionLayout"] == {"queryHeads": 32, "kvHeads": 32, "headDim": 128}


def test_llama_kv_cache_formula_and_grouped_query_reduction() -> None:
    tensors = [{"name": "weights", "shape": [7_000_000_000], "dtype": "F16", "byteLength": 14_000_000_000}]
    full = estimate_model_memory(llama_spec(), tensors, 2048, activation_dtype="F16")
    grouped = estimate_model_memory(llama_spec(kv_heads=8), tensors, 2048, activation_dtype="F16")
    assert full["kvCache"]["bytes"] == 1_073_741_824
    assert grouped["kvCache"]["bytes"] == 268_435_456
    assert full["weights"]["bytes"] == 14_000_000_000
    assert full["weights"]["confidence"] == "exact"
    assert full["overhead"]["bytes"] == math.ceil((full["weights"]["bytes"] + full["kvCache"]["bytes"] + full["activations"]["bytes"] + full["hooks"]["bytes"]) * 0.2)


def test_gpt2_small_hand_computed_weights_and_kv_cache() -> None:
    spec = model_spec_from_config(
        {"model_type": "gpt2", "n_layer": 12, "n_embd": 768, "n_head": 12, "n_inner": 3072, "vocab_size": 50257, "n_positions": 1024, "torch_dtype": "float32", "tie_word_embeddings": True},
        "f" * 64,
    )
    result = estimate_model_memory(
        spec,
        [{"name": "gpt2-small-unique-weights", "shape": [124_439_808], "dtype": "F32", "byteLength": 497_759_232}],
        1024,
    )
    assert result["weights"]["bytes"] == 497_759_232
    assert result["kvCache"]["bytes"] == 75_497_472


def test_tied_embedding_alias_is_counted_once() -> None:
    spec = llama_spec()
    tied = ModelSpec.from_dict({**spec.to_dict(), "tiedEmbeddings": True})
    result = estimate_model_memory(
        tied,
        [
            {"name": "model.embed_tokens.weight", "shape": [10, 4], "dtype": "F16", "byteLength": 80},
            {"name": "lm_head.weight", "shape": [10, 4], "dtype": "F16", "byteLength": 80, "tiedTo": "model.embed_tokens.weight"},
        ],
        8,
        activation_dtype="F16",
    )
    assert result["weights"]["bytes"] == 80


def test_tied_weight_alias_graph_rejects_cycles_and_counts_a_valid_chain_once() -> None:
    spec = model_spec_from_config({"model_type": "llama", "tie_word_embeddings": False}, "a" * 64)

    def tensor(name: str, tied_to: str | None = None) -> dict[str, object]:
        return {"name": name, "shape": [10, 4], "dtype": "F16", "byteLength": 80, **({"tiedTo": tied_to} if tied_to is not None else {})}

    with pytest.raises(ValueError, match="cannot alias itself"):
        estimate_model_memory(spec, [tensor("self", "self")], 8)
    with pytest.raises(ValueError, match="contains a cycle"):
        estimate_model_memory(spec, [tensor("a", "b"), tensor("b", "a")], 8)
    with pytest.raises(ValueError, match="tiedTo must name a tensor"):
        estimate_model_memory(spec, [{**tensor("malformed"), "tiedTo": 7}], 8)  # type: ignore[list-item]
    chain = estimate_model_memory(spec, [tensor("a", "b"), tensor("b", "c"), tensor("c")], 8)
    assert chain["weights"]["bytes"] == 80
    assert chain["weights"]["confidence"] == "exact"

    tied_spec = model_spec_from_config({"model_type": "llama", "tie_word_embeddings": True}, "b" * 64)
    explicit_reverse = estimate_model_memory(
        tied_spec,
        [
            {"name": "model.embed_tokens.weight", "shape": [10, 4], "dtype": "F16", "byteLength": 80, "tiedTo": "lm_head.weight"},
            {"name": "lm_head.weight", "shape": [10, 4], "dtype": "F16", "byteLength": 80},
        ],
        8,
    )
    assert explicit_reverse["weights"]["bytes"] == 80
    assert explicit_reverse["weights"]["confidence"] == "exact"


def test_tied_embedding_name_pairs_are_conservative_when_missing_or_mismatched() -> None:
    pairs = (
        ("gpt2", "transformer.wte.weight", "lm_head.weight"),
        ("gpt_neox", "gpt_neox.embed_in.weight", "embed_out.weight"),
        ("pythia", "gpt_neox.embed_in.weight", "embed_out.weight"),
        ("llama", "model.embed_tokens.weight", "lm_head.weight"),
        ("mistral", "model.embed_tokens.weight", "lm_head.weight"),
        ("qwen2", "model.embed_tokens.weight", "lm_head.weight"),
    )
    for model_type, input_name, output_name in pairs:
        spec = model_spec_from_config({"model_type": model_type, "tie_word_embeddings": True}, "b" * 64)
        input_tensor = {"name": input_name, "shape": [10, 4], "dtype": "F16", "byteLength": 80}
        output_tensor = {"name": output_name, "shape": [10, 4], "dtype": "F16", "byteLength": 80}

        matching = estimate_model_memory(spec, [input_tensor, output_tensor], 8)
        assert matching["weights"]["bytes"] == 80, model_type
        assert matching["weights"]["confidence"] == "estimate"
        assert "tie_word_embeddings" in " ".join(matching["weights"]["assumptions"])
        assert "metadata cannot verify resident parameter aliasing" in " ".join(matching["weights"]["assumptions"])

        missing = estimate_model_memory(spec, [input_tensor], 8)
        assert missing["weights"]["bytes"] == 80, model_type
        assert missing["weights"]["confidence"] == "estimate"
        assert "counted available tensor bytes separately" in " ".join(missing["weights"]["assumptions"])

        mismatched = estimate_model_memory(spec, [input_tensor, {**output_tensor, "shape": [10, 5], "byteLength": 100}], 8)
        assert mismatched["weights"]["bytes"] == 180, model_type
        assert mismatched["weights"]["confidence"] == "estimate"

    aggregate_spec = model_spec_from_config({"model_type": "llama", "tie_word_embeddings": True}, "c" * 64)
    aggregate = estimate_model_memory(aggregate_spec, [{"name": "safetensors-aggregate", "shape": [80], "dtype": "F16", "byteLength": 160}], 8)
    assert aggregate["weights"]["bytes"] == 160
    assert aggregate["weights"]["confidence"] == "estimate"
    assert "not both present" in " ".join(aggregate["weights"]["assumptions"])


def test_model_spec_uses_pinned_family_kv_defaults_and_preserves_ambiguous_unknowns() -> None:
    base = {"num_hidden_layers": 2, "hidden_size": 128, "num_attention_heads": 32, "intermediate_size": 64, "vocab_size": 100, "torch_dtype": "float16"}
    expected = {
        "gpt2": 32,
        "gpt_neox": 32,
        "pythia": 32,
        "llama": 32,
        "mistral": 8,
        "mixtral": 8,
        "qwen2": 32,
    }
    for model_type, kv_heads in expected.items():
        spec = model_spec_from_config({**base, "model_type": model_type}, "d" * 64)
        assert spec.num_kv_heads == kv_heads, model_type
        estimate = estimate_model_memory(spec, [{"name": "w", "shape": [1], "dtype": "F16", "byteLength": 2}], 4)
        assert estimate["kvCache"]["bytes"] == 128 * kv_heads, model_type

    incompatible_qwen = model_spec_from_config({**base, "model_type": "qwen2", "num_attention_heads": 16}, "e" * 64)
    assert incompatible_qwen.num_kv_heads is None
    malformed_kv = model_spec_from_config({**base, "model_type": "llama", "num_key_value_heads": 0}, "e" * 64)
    assert malformed_kv.num_kv_heads is None
    ambiguous = model_spec_from_config({**base, "model_type": "future-model"}, "f" * 64)
    assert ambiguous.num_kv_heads is None


def test_estimate_increases_with_context_and_dtype_width_and_prices_hooks() -> None:
    spec = model_spec_from_config(
        {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 16, "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 32, "vocab_size": 100, "torch_dtype": "float16"},
        "e" * 64,
    )
    tensors = [{"name": "w", "shape": [16], "dtype": "F16", "byteLength": 32}]
    hooks = [{"name": "attn_pattern", "layerCount": 1}]
    short = estimate_model_memory(spec, tensors, 16, activation_dtype="F16", hooks=hooks)
    long = estimate_model_memory(spec, tensors, 32, activation_dtype="F16", hooks=hooks)
    wide = estimate_model_memory(spec, tensors, 16, activation_dtype="F32", hooks=hooks)
    assert long["totalBytes"] > short["totalBytes"]
    assert wide["hooks"]["bytes"] > short["hooks"]["bytes"]
    assert short["hooks"]["bytes"] == 4 * 16 * 16 * 2


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_estimator_rejects_invalid_context(invalid: object) -> None:
    with pytest.raises(ValueError, match="context_length"):
        estimate_model_memory(llama_spec(), [], invalid)  # type: ignore[arg-type]
