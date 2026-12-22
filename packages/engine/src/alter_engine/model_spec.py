"""Versioned, family-neutral model metadata and canonical hook vocabulary."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

MODEL_SPEC_SCHEMA_VERSION = "1.0"
CANONICAL_HOOK_NAMES = (
    "embed", "resid_pre", "attn_in", "attn_out", "attn_pattern",
    "mlp_in", "mlp_out", "resid_post", "ln_final", "logits",
)
CanonicalHookName = Literal[
    "embed", "resid_pre", "attn_in", "attn_out", "attn_pattern",
    "mlp_in", "mlp_out", "resid_post", "ln_final", "logits",
]
DTYPE_GROUPS = ("default", "embeddings", "attention", "mlp", "output", "kvCache")
MODEL_SPEC_KEYS = (
    "schemaVersion", "familyId", "modelType", "numLayers", "hiddenSize", "numAttentionHeads", "numKvHeads",
    "headDim", "intermediateSize", "vocabSize", "maxPositionEmbeddings", "tensorDTypes", "tiedEmbeddings",
    "numExperts", "expertsPerToken", "configSha256",
)
KNOWN_MODEL_TYPES = {"gpt2", "gpt_neox", "pythia", "llama", "mistral", "mixtral", "qwen2", "qwen2_moe"}
KV_HEADS_DEFAULT_TO_QUERY = {"gpt2", "gpt_neox", "pythia", "llama"}
KV_HEADS_FIXED_DEFAULT = {"mistral": 8, "mixtral": 8, "qwen2": 32}
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")

HOOK_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {"name": "embed", "scope": "model", "stage": "at the input to the first transformer layer; positional information may be combined with the token embedding or encoded in attention", "shape": ["batch", "sequence", "hidden_size"], "description": "Embedding stream entering the first transformer layer."},
    {"name": "resid_pre", "scope": "layer", "stage": "at the start of a transformer layer, before its attention branch", "shape": ["batch", "sequence", "hidden_size"], "description": "Residual stream entering a layer."},
    {"name": "attn_in", "scope": "layer", "stage": "after the layer's attention input normalization and before Q/K/V projections", "shape": ["batch", "sequence", "hidden_size"], "description": "Normalized input to the attention projections."},
    {"name": "attn_out", "scope": "layer", "stage": "after attention aggregation and output projection, before residual addition", "shape": ["batch", "sequence", "hidden_size"], "description": "Attention branch output in residual-stream width."},
    {"name": "attn_pattern", "scope": "layer", "stage": "after attention scores are normalized, before value aggregation", "shape": ["batch", "attention_heads", "query_sequence", "key_sequence"], "description": "Per-head attention probabilities."},
    {"name": "mlp_in", "scope": "layer", "stage": "after the layer's MLP input normalization and before its input projection", "shape": ["batch", "sequence", "hidden_size"], "description": "Normalized input to the MLP branch."},
    {"name": "mlp_out", "scope": "layer", "stage": "after the MLP output projection, before residual addition", "shape": ["batch", "sequence", "hidden_size"], "description": "MLP branch output in residual-stream width."},
    {"name": "resid_post", "scope": "layer", "stage": "after all residual additions in a transformer layer", "shape": ["batch", "sequence", "hidden_size"], "description": "Residual stream leaving a layer."},
    {"name": "ln_final", "scope": "model", "stage": "after the final normalization and before the output projection", "shape": ["batch", "sequence", "hidden_size"], "description": "Final normalized hidden state."},
    {"name": "logits", "scope": "model", "stage": "after the output projection", "shape": ["batch", "sequence", "vocab_size"], "description": "Unnormalized vocabulary scores."},
)


def _positive_int_or_none(value: object, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0 or value > 2**53 - 1:
        raise ValueError(f"ModelSpec {name} must be a positive safe integer or null.")
    return value


@dataclass(frozen=True)
class ModelSpec:
    schema_version: str
    family_id: str
    model_type: str | None
    num_layers: int | None
    hidden_size: int | None
    num_attention_heads: int | None
    num_kv_heads: int | None
    head_dim: int | None
    intermediate_size: int | None
    vocab_size: int | None
    max_position_embeddings: int | None
    tensor_dtypes: dict[str, str | None]
    tied_embeddings: bool | None
    num_experts: int | None
    experts_per_token: int | None
    config_sha256: str

    def to_dict(self) -> dict[str, Any]:
        result = {
            "schemaVersion": self.schema_version,
            "familyId": self.family_id,
            "modelType": self.model_type,
            "numLayers": self.num_layers,
            "hiddenSize": self.hidden_size,
            "numAttentionHeads": self.num_attention_heads,
            "numKvHeads": self.num_kv_heads,
            "headDim": self.head_dim,
            "intermediateSize": self.intermediate_size,
            "vocabSize": self.vocab_size,
            "maxPositionEmbeddings": self.max_position_embeddings,
            "tensorDTypes": dict(self.tensor_dtypes),
            "tiedEmbeddings": self.tied_embeddings,
            "numExperts": self.num_experts,
            "expertsPerToken": self.experts_per_token,
            "configSha256": self.config_sha256,
        }
        validate_model_spec(result)
        return result

    @classmethod
    def from_dict(cls, value: object) -> ModelSpec:
        checked = validate_model_spec(value)
        return cls(
            schema_version=checked["schemaVersion"], family_id=checked["familyId"], model_type=checked["modelType"],
            num_layers=checked["numLayers"], hidden_size=checked["hiddenSize"], num_attention_heads=checked["numAttentionHeads"],
            num_kv_heads=checked["numKvHeads"], head_dim=checked["headDim"], intermediate_size=checked["intermediateSize"],
            vocab_size=checked["vocabSize"], max_position_embeddings=checked["maxPositionEmbeddings"],
            tensor_dtypes=checked["tensorDTypes"], tied_embeddings=checked["tiedEmbeddings"], num_experts=checked["numExperts"],
            experts_per_token=checked["expertsPerToken"], config_sha256=checked["configSha256"],
        )


@dataclass(frozen=True)
class ModelReport:
    spec: ModelSpec
    layer_count: int | None
    attention_layout: dict[str, int | None]
    parameter_count: int | None
    parameter_count_confidence: str
    tensor_count: int
    bytes_by_dtype: dict[str, int]
    tensor_bytes: int | None
    tensor_bytes_confidence: str
    files: list[dict[str, str]]
    support_status: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        if self.parameter_count_confidence not in {"exact", "estimate", "unknown"}:
            raise ValueError("ModelReport parameter count confidence is invalid.")
        if self.tensor_bytes_confidence not in {"exact", "estimate", "unknown"}:
            raise ValueError("ModelReport tensor byte confidence is invalid.")
        if self.support_status not in {"supported", "not-yet-supported", "unknown"}:
            raise ValueError("ModelReport support status is invalid.")
        return {
            "schemaVersion": MODEL_SPEC_SCHEMA_VERSION,
            "spec": self.spec.to_dict(),
            "layerCount": self.layer_count,
            "attentionLayout": dict(self.attention_layout),
            "parameterCount": self.parameter_count,
            "parameterCountConfidence": self.parameter_count_confidence,
            "tensorCount": self.tensor_count,
            "bytesByDType": dict(self.bytes_by_dtype),
            "tensorBytes": self.tensor_bytes,
            "tensorBytesConfidence": self.tensor_bytes_confidence,
            "files": [dict(item) for item in self.files],
            "supportStatus": self.support_status,
            "warnings": list(self.warnings),
        }


def validate_model_spec(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("ModelSpec must be a JSON object.")
    if set(value) != set(MODEL_SPEC_KEYS):
        raise ValueError("ModelSpec has missing or unknown fields.")
    if value["schemaVersion"] != MODEL_SPEC_SCHEMA_VERSION:
        raise ValueError("ModelSpec schemaVersion is not supported.")
    if not isinstance(value["familyId"], str) or not value["familyId"].strip():
        raise ValueError("ModelSpec familyId must be a non-empty string.")
    if value["modelType"] is not None and (not isinstance(value["modelType"], str) or not value["modelType"].strip()):
        raise ValueError("ModelSpec modelType must be a non-empty string or null.")
    for key in MODEL_SPEC_KEYS[3:11]:
        _positive_int_or_none(value[key], key)
    dtypes = value["tensorDTypes"]
    if not isinstance(dtypes, dict) or set(dtypes) != set(DTYPE_GROUPS):
        raise ValueError("ModelSpec tensorDTypes must contain exactly the supported groups.")
    if any(dtype is not None and (not isinstance(dtype, str) or not dtype.strip()) for dtype in dtypes.values()):
        raise ValueError("ModelSpec dtypes must be non-empty strings or null.")
    tied = value["tiedEmbeddings"]
    if tied is not None and type(tied) is not bool:
        raise ValueError("ModelSpec tiedEmbeddings must be boolean or null.")
    _positive_int_or_none(value["numExperts"], "numExperts")
    _positive_int_or_none(value["expertsPerToken"], "expertsPerToken")
    digest = value["configSha256"]
    if not isinstance(digest, str) or SHA256_RE.fullmatch(digest) is None:
        raise ValueError("ModelSpec configSha256 must be a lowercase SHA-256 hex digest.")
    return value


def _config_int(config: dict[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        value = config.get(name)
        if type(value) is int and 0 < value <= 2**53 - 1:
            return value
    return None


def _config_dtype(config: dict[str, Any]) -> str | None:
    value = config.get("torch_dtype", config.get("dtype"))
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.lower().removeprefix("torch.")
    aliases = {"float16": "F16", "half": "F16", "fp16": "F16", "bfloat16": "BF16", "bf16": "BF16", "float32": "F32", "fp32": "F32", "float64": "F64", "fp64": "F64"}
    return aliases.get(normalized, value.upper())


def model_spec_from_config(config: dict[str, Any], config_sha256: str) -> ModelSpec:
    if SHA256_RE.fullmatch(config_sha256) is None:
        raise ValueError("config_sha256 must be a lowercase SHA-256 hex digest.")
    raw_type_value = config.get("model_type")
    raw_type = raw_type_value.strip() if isinstance(raw_type_value, str) and raw_type_value.strip() else None
    normalized_type = raw_type.lower().replace("-", "_") if raw_type else ""
    family_id = normalized_type if normalized_type in KNOWN_MODEL_TYPES else "unknown"
    num_layers = _config_int(config, ("num_hidden_layers", "n_layer", "num_layers", "n_layers"))
    hidden_size = _config_int(config, ("hidden_size", "n_embd", "d_model"))
    num_attention_heads = _config_int(config, ("num_attention_heads", "n_head", "n_heads"))
    kv_head_keys = ("num_key_value_heads", "num_kv_heads", "n_head_kv")
    configured_kv_heads = _config_int(config, kv_head_keys)
    has_invalid_configured_kv_heads = any(config.get(key) is not None for key in kv_head_keys) and configured_kv_heads is None
    if has_invalid_configured_kv_heads:
        candidate_kv_heads = None
    elif configured_kv_heads is None:
        if normalized_type in KV_HEADS_DEFAULT_TO_QUERY:
            candidate_kv_heads = num_attention_heads
        else:
            candidate_kv_heads = KV_HEADS_FIXED_DEFAULT.get(normalized_type)
    else:
        candidate_kv_heads = configured_kv_heads
    num_kv_heads = candidate_kv_heads
    if num_kv_heads is not None and num_attention_heads is not None and (
        num_kv_heads > num_attention_heads or num_attention_heads % num_kv_heads != 0
    ):
        num_kv_heads = None
    head_dim = _config_int(config, ("head_dim", "kv_channels"))
    if head_dim is None and hidden_size and num_attention_heads and hidden_size % num_attention_heads == 0:
        head_dim = hidden_size // num_attention_heads
    dtype = _config_dtype(config)
    return ModelSpec.from_dict({
        "schemaVersion": MODEL_SPEC_SCHEMA_VERSION,
        "familyId": family_id,
        "modelType": raw_type,
        "numLayers": num_layers,
        "hiddenSize": hidden_size,
        "numAttentionHeads": num_attention_heads,
        "numKvHeads": num_kv_heads,
        "headDim": head_dim,
        "intermediateSize": _config_int(config, ("intermediate_size", "n_inner", "ffn_dim", "d_ff")),
        "vocabSize": _config_int(config, ("vocab_size",)),
        "maxPositionEmbeddings": _config_int(config, ("max_position_embeddings", "n_positions", "n_ctx")),
        "tensorDTypes": {"default": dtype, "embeddings": None, "attention": None, "mlp": None, "output": None, "kvCache": None},
        "tiedEmbeddings": config.get("tie_word_embeddings") if type(config.get("tie_word_embeddings")) is bool else None,
        "numExperts": _config_int(config, ("num_experts", "num_local_experts", "n_experts")),
        "expertsPerToken": _config_int(config, ("experts_per_token", "num_experts_per_tok", "top_k")),
        "configSha256": config_sha256,
    })


def serialize_model_spec(spec: ModelSpec | dict[str, Any]) -> str:
    value = spec.to_dict() if isinstance(spec, ModelSpec) else validate_model_spec(spec)
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def deserialize_model_spec(raw: str) -> ModelSpec:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("ModelSpec JSON is invalid.") from exc
    return ModelSpec.from_dict(value)


def canonical_hook_manifest() -> dict[str, Any]:
    return {"schemaVersion": MODEL_SPEC_SCHEMA_VERSION, "hooks": [dict(hook, shape=list(hook["shape"])) for hook in HOOK_DEFINITIONS]}


def serialize_canonical_hook_manifest() -> str:
    return json.dumps(canonical_hook_manifest(), separators=(",", ":"), ensure_ascii=False)


def deserialize_canonical_hook_manifest(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Hook manifest JSON is invalid.") from exc
    if value != canonical_hook_manifest():
        raise ValueError("Canonical hook manifest differs from the versioned vocabulary.")
    return value
