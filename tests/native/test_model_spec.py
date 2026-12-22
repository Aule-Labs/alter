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
