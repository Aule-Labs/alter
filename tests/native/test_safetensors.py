from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Self

import pytest
from alter_engine import safetensors
from alter_engine.errors import EngineError
from alter_engine.experiments import create_artifact
from alter_engine.safetensors import inspect_model, list_tensors, tensor_stats


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]], *, header_override: bytes | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = bytearray()
    header: dict[str, object] = {}
    for name, dtype, shape, payload in tensors:
        start = len(data)
        data.extend(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}
    if header_override is None:
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * ((8 - len(encoded) % 8) % 8)
    else:
        encoded = header_override
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def f32(*values: float) -> bytes:
    return struct.pack("<" + "f" * len(values), *values)


def create_gpt2_model(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": "gpt2", "n_layer": 1, "n_head": 2, "n_embd": 4,
        "n_inner": 8, "vocab_size": 16, "n_positions": 32,
    }), encoding="utf-8")
    write_safetensors(root / "model.safetensors", [
        ("transformer.h.0.mlp.c_fc.weight", "F32", [2, 2], f32(1, -2, 0, 3)),
        ("transformer.h.0.attn.c_attn.weight", "F32", [1, 12], f32(*range(12))),
    ])
    return root


def test_inspect_reports_real_safetensors_metadata_and_contract_fields(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")

    manifest = inspect_model(model)

    assert manifest["schemaVersion"] == "1.0"
    assert manifest["architecture"] == "gpt2"
    assert manifest["architectureDetails"] == {
        "modelType": "gpt2", "layers": 1, "attentionHeads": 2, "hiddenSize": 4,
        "mlpSize": 8, "vocabularySize": 16, "contextLength": 32,
    }
    assert manifest["parameterCount"] == 16
    assert manifest["tensorCount"] == 2
    assert manifest["totalFileBytes"] >= (model / "model.safetensors").stat().st_size
    assert manifest["fingerprint"].startswith("manifest-sha256:")
    assert "component-importance-scan" in manifest["supportedOperations"]
    assert "autonomous-optimization" in manifest["supportedOperations"]
    assert "checkpoint-export" in manifest["supportedOperations"]
    assert any("checkpointContent separately records streamed hashes" in item for item in manifest["limitations"])


def test_inspect_uses_gpt2_default_mlp_width_when_n_inner_is_null(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "gpt2-default-inner")
    config_path = model / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["n_inner"] = None
    config_path.write_text(json.dumps(config), encoding="utf-8")

    manifest = inspect_model(model)

    assert manifest["architectureDetails"]["mlpSize"] == 4 * manifest["architectureDetails"]["hiddenSize"]
    assert len(manifest["checkpointContent"]["sha256"]) == 64


def test_manifest_advertises_autonomous_optimization_only_for_verified_gpt2(tmp_path: Path) -> None:
    gpt2 = inspect_model(create_gpt2_model(tmp_path / "gpt2"))
    llama_path = tmp_path / "llama"
    llama_path.mkdir()
    (llama_path / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "hidden_size": 4,
        "intermediate_size": 8,
        "vocab_size": 16,
        "max_position_embeddings": 32,
    }), encoding="utf-8")
    write_safetensors(llama_path / "model.safetensors", [
        ("model.layers.0.mlp.gate_proj.weight", "F32", [4, 8], f32(*range(32))),
    ])
    llama = inspect_model(llama_path)

    assert "autonomous-optimization" in gpt2["supportedOperations"]
    assert "checkpoint-export" in gpt2["supportedOperations"]
    assert "autonomous-optimization" not in llama["supportedOperations"]
    assert "checkpoint-export" not in llama["supportedOperations"]
    assert "next-token-evaluation" in llama["supportedOperations"]


def test_inspect_preserves_safe_hugging_face_repo_id(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")
    config_path = model / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["_name_or_path"] = "openai-community/gpt2"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    manifest = inspect_model(model)

    assert manifest["modelId"] == "openai-community/gpt2"
    assert manifest["displayName"] == "openai-community/gpt2"


@pytest.mark.parametrize("source_path", [
    r"C:\Users\private-user\private-checkpoint",
    "/home/private-user/private-checkpoint",
])
def test_path_like_model_source_never_enters_manifest_or_artifact(tmp_path: Path, source_path: str) -> None:
    model = create_gpt2_model(tmp_path / "first")
    config_path = model / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["_name_or_path"] = source_path
    config_path.write_text(json.dumps(config), encoding="utf-8")

    manifest = inspect_model(model)
    artifact = create_artifact(
        {
            "modelId": manifest["modelId"],
            "backend": "pytorch-cpu",
            "evaluation": {},
            "interventions": [],
            "resourceBudget": {},
        },
        {"schemaVersion": "1.0", "experimentId": "privacy-test", "elapsedMs": 1},
        model_path=model,
    )

    assert manifest["modelId"].startswith("local-gpt2-")
    assert manifest["displayName"] == "Local gpt2 model"
    assert source_path not in json.dumps(manifest)
    assert source_path not in json.dumps(artifact)
    assert artifact["model"]["modelId"] == manifest["modelId"]


def test_local_identity_and_fingerprint_are_stable_across_path_changes(tmp_path: Path) -> None:
    paths = [r"D:\users\alice\weights", "/mnt/private/alice/weights"]
    manifests = []
    for index, source_path in enumerate(paths):
        model = create_gpt2_model(tmp_path / f"copy-{index}")
        config_path = model / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["_name_or_path"] = source_path
        config_path.write_text(json.dumps(config), encoding="utf-8")
        manifests.append(inspect_model(model))

    assert manifests[0]["modelId"] == manifests[1]["modelId"]
    assert manifests[0]["fingerprint"] == manifests[1]["fingerprint"]


def test_list_tensors_filters_without_dumping_payload(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")

    listed = list_tensors(model, layer=0, component="mlp", limit=1)

    assert len(listed) == 1
    assert listed[0]["name"] == "transformer.h.0.mlp.c_fc.weight"
    assert listed[0]["shape"] == [2, 2]
    assert listed[0]["elementCount"] == 4


def test_tensor_statistics_are_numerically_correct(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")

    stats = tensor_stats(model, "transformer.h.0.mlp.c_fc.weight")

    assert stats["minimum"] == -2
    assert stats["maximum"] == 3
    assert stats["mean"] == pytest.approx(0.5)
    assert stats["variance"] == pytest.approx(3.25)
    assert stats["l1Norm"] == 6
    assert stats["l2Norm"] == pytest.approx(math.sqrt(14))
    assert stats["zeroCount"] == 1
    assert stats["zeroFraction"] == pytest.approx(0.25)
    assert stats["sampling"]["approximate"] is False


def test_large_tensor_statistics_use_reported_deterministic_stride(tmp_path: Path) -> None:
    model = tmp_path / "sample.safetensors"
    write_safetensors(model, [("values", "F32", [5], f32(1, 2, 3, 4, 5))])

    stats = tensor_stats(model, "values", max_elements=2, seed=7)

    assert stats["sampling"] == {"method": "deterministic-stride", "seed": 7, "approximate": True, "stride": 3, "offset": 1}
    assert stats["sampledElementCount"] == 2
    assert stats["mean"] == pytest.approx(3.5)


@pytest.mark.parametrize("seed", [-1, True, 1.5, (1 << 53)])
def test_tensor_statistics_reject_non_contract_seeds(tmp_path: Path, seed: int) -> None:
    model = tmp_path / "sample.safetensors"
    write_safetensors(model, [("values", "F32", [2], f32(1, 2))])

    with pytest.raises(EngineError, match="seed must be a non-negative safe integer") as error:
        tensor_stats(model, "values", seed=seed)

    assert error.value.code == "INVALID_REQUEST"


def test_bfloat16_statistics_decode_values(tmp_path: Path) -> None:
    model = tmp_path / "bf16.safetensors"
    # bfloat16 encodes a float32 by preserving its high 16 bits.
    values = [int.from_bytes(struct.pack("<f", value)[2:], "little") for value in (1.0, -2.0)]
    payload = struct.pack("<HH", *values)
    write_safetensors(model, [("values", "BF16", [2], payload)])

    stats = tensor_stats(model, "values")

    assert stats["mean"] == pytest.approx(-0.5)
    assert stats["minimum"] == -2
    assert stats["maximum"] == 1


def test_extreme_finite_values_do_not_emit_non_finite_json_numbers(tmp_path: Path) -> None:
    model = tmp_path / "extreme.safetensors"
    payload = struct.pack("<dd", 1e308, -1e308)
    write_safetensors(model, [("values", "F64", [2], payload)])

    stats = tensor_stats(model, "values")

    assert stats["mean"] == 0
    assert stats["variance"] is None
    assert stats["l1Norm"] is None
    assert stats["l2Norm"] == pytest.approx(math.sqrt(2) * 1e308)
    assert set(stats["overflowedStatistics"]) == {"variance", "l1Norm"}


@pytest.mark.parametrize(
    "offsets",
    ([-1, 4], [0, 8], [4, 4]),
)
def test_rejects_negative_out_of_bounds_and_truncated_tensor_ranges(tmp_path: Path, offsets: list[int]) -> None:
    model = tmp_path / "bad-range.safetensors"
    header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": offsets}}).encode()
    write_safetensors(model, [], header_override=header)
    model.write_bytes(model.read_bytes() + f32(1))

    with pytest.raises(EngineError) as error:
        inspect_model(model)

    assert error.value.code == "TENSOR_INVALID"


@pytest.mark.parametrize("data", [b"", b"1234567", struct.pack("<Q", 100) + b"{}"])
def test_rejects_truncated_or_oversized_headers(tmp_path: Path, data: bytes) -> None:
    model = tmp_path / "broken.safetensors"
    model.write_bytes(data)

    with pytest.raises(EngineError) as error:
        inspect_model(model)

    assert error.value.code == "MODEL_INVALID"


def test_rejects_invalid_json_header(tmp_path: Path) -> None:
    model = tmp_path / "broken.safetensors"
    write_safetensors(model, [], header_override=b"{invalid ")

    with pytest.raises(EngineError, match="Safetensors header"):
        inspect_model(model)


def test_bounded_json_read_rejects_file_growth_after_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")
    grown_content = b"{}" + b" " * 100
    read_sizes: list[int] = []
    reported_sizes = iter((2, len(grown_content)))

    class GrowingReader:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def fileno(self) -> int:
            return 7

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return grown_content if size < 0 else grown_content[:size]

    original_open = Path.open

    def open_growing_file(target: Path, mode: str = "r", *args: object, **kwargs: object) -> GrowingReader:
        if target == path and mode == "rb":
            return GrowingReader()
        return original_open(target, mode, *args, **kwargs)

    def racing_fstat(_file_descriptor: int) -> SimpleNamespace:
        return SimpleNamespace(st_size=next(reported_sizes))

    monkeypatch.setattr(Path, "open", open_growing_file)
    monkeypatch.setattr(safetensors, "_fstat", racing_fstat)

    with pytest.raises(EngineError, match="exceeds the 16 byte parsing limit") as error:
        safetensors._read_json(path, 16, "model config")

    assert error.value.code == "MODEL_INVALID"
    assert read_sizes == [16]


def test_rejects_duplicate_json_tensor_names(tmp_path: Path) -> None:
    model = tmp_path / "duplicate.safetensors"
    header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    write_safetensors(model, [], header_override=header)

    with pytest.raises(EngineError, match="Safetensors header"):
        inspect_model(model)


def test_rejects_inconsistent_tensor_byte_length(tmp_path: Path) -> None:
    model = tmp_path / "wrong-length.safetensors"
    header = b'{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}'
    write_safetensors(model, [], header_override=header)

    with pytest.raises(EngineError) as error:
        inspect_model(model)

    assert error.value.code == "TENSOR_INVALID"


def test_rejects_overlapping_tensor_ranges(tmp_path: Path) -> None:
    model = tmp_path / "overlap.safetensors"
    header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    write_safetensors(model, [], header_override=header + b" ")
    model.write_bytes(model.read_bytes() + f32(1))

    with pytest.raises(EngineError, match="overlap"):
        inspect_model(model)


def test_rejects_unknown_dtypes_and_zero_dimensions(tmp_path: Path) -> None:
    for name, dtype, shape in (("dtype", "F8_E4M3", [1]), ("shape", "F32", [0])):
        model = tmp_path / f"{name}.safetensors"
        header = json.dumps({"x": {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}}).encode()
        write_safetensors(model, [], header_override=header)
        with pytest.raises(EngineError):
            inspect_model(model)


def test_supports_indexed_shards_and_checks_index_mapping(tmp_path: Path) -> None:
    model = tmp_path / "sharded"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    write_safetensors(model / "model-00001-of-00002.safetensors", [("left", "F32", [1], f32(1))])
    write_safetensors(model / "model-00002-of-00002.safetensors", [("right", "F32", [1], f32(2))])
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "left": "model-00001-of-00002.safetensors", "right": "model-00002-of-00002.safetensors",
    }}), encoding="utf-8")

    assert inspect_model(model)["tensorCount"] == 2

    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"left": "model-00002-of-00002.safetensors"}}), encoding="utf-8")
    with pytest.raises(EngineError) as error:
        inspect_model(model)
    assert error.value.code == "TENSOR_INVALID"


def test_preflights_aggregate_header_bytes_before_parsing_any_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "large-headers"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    write_safetensors(model / "part-1.safetensors", [("left", "F32", [1], f32(1))])
    write_safetensors(model / "part-2.safetensors", [("right", "F32", [1], f32(2))])
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "left": "part-1.safetensors", "right": "part-2.safetensors",
    }}), encoding="utf-8")
    first_header_length = struct.unpack("<Q", (model / "part-1.safetensors").read_bytes()[:8])[0]
    second_header_length = struct.unpack("<Q", (model / "part-2.safetensors").read_bytes()[:8])[0]
    monkeypatch.setattr(safetensors, "MAX_TOTAL_HEADER_BYTES", max(first_header_length, second_header_length))

    def parse_must_not_run(*_args: object, **_kwargs: object) -> object:
        pytest.fail("header JSON parsing began before aggregate preflight rejected the model")

    monkeypatch.setattr(safetensors, "_parse_shard", parse_must_not_run)
    with pytest.raises(EngineError, match="Combined Safetensors headers") as error:
        inspect_model(model)

    assert error.value.code == "MODEL_INVALID"


def test_preflights_single_header_cap_before_parsing_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "large-single-header.safetensors"
    write_safetensors(model, [("weight", "F32", [1], f32(1))])
    monkeypatch.setattr(safetensors, "MAX_HEADER_BYTES", 1)

    def parse_must_not_run(*_args: object, **_kwargs: object) -> object:
        pytest.fail("header JSON parsing began before the per-shard cap rejected the model")

    monkeypatch.setattr(safetensors, "_parse_shard", parse_must_not_run)
    with pytest.raises(EngineError, match="header length") as error:
        inspect_model(model)

    assert error.value.code == "MODEL_INVALID"


def test_rejects_excessive_shard_count_before_reading_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "many-shards"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    write_safetensors(model / "part-1.safetensors", [("left", "F32", [1], f32(1))])
    write_safetensors(model / "part-2.safetensors", [("right", "F32", [1], f32(2))])
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "left": "part-1.safetensors", "right": "part-2.safetensors",
    }}), encoding="utf-8")
    monkeypatch.setattr(safetensors, "MAX_SHARDS", 1)

    def parse_must_not_run(*_args: object, **_kwargs: object) -> object:
        pytest.fail("shard parsing began before the shard-count limit rejected the model")

    monkeypatch.setattr(safetensors, "_parse_shard", parse_must_not_run)
    with pytest.raises(EngineError, match="shard limit") as error:
        inspect_model(model)

    assert error.value.code == "MODEL_INVALID"


def test_rejects_per_shard_and_aggregate_tensor_count_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(safetensors, "MAX_TENSORS", 1)
    single = tmp_path / "too-many-tensors.safetensors"
    write_safetensors(single, [
        ("left", "F32", [1], f32(1)),
        ("right", "F32", [1], f32(2)),
    ])

    with pytest.raises(EngineError, match="tensor limit") as shard_error:
        inspect_model(single)
    assert shard_error.value.code == "MODEL_INVALID"

    monkeypatch.setattr(safetensors, "MAX_TENSORS", 2)
    model = tmp_path / "aggregate-tensor-count"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    write_safetensors(model / "part-1.safetensors", [
        ("left", "F32", [1], f32(1)),
        ("unlisted", "F32", [1], f32(3)),
    ])
    write_safetensors(model / "part-2.safetensors", [("right", "F32", [1], f32(2))])
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "left": "part-1.safetensors", "right": "part-2.safetensors",
    }}), encoding="utf-8")

    with pytest.raises(EngineError, match="model exceeds the 2 tensor limit") as aggregate_error:
        inspect_model(model)
    assert aggregate_error.value.code == "MODEL_INVALID"


def test_enforces_combined_model_byte_budget(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")

    with pytest.raises(EngineError) as error:
        inspect_model(model, max_model_bytes=10)

    assert error.value.code == "MODEL_TOO_LARGE"


def test_rejects_unsafe_model_formats(tmp_path: Path) -> None:
    model = tmp_path / "pytorch_model.bin"
    model.write_bytes(b"pickle payload")

    with pytest.raises(EngineError) as error:
        inspect_model(model)

    assert error.value.code == "MODEL_FORMAT_UNSUPPORTED"
