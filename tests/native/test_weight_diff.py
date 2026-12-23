from __future__ import annotations

import json
import math
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from alter_engine.errors import EngineError
from alter_engine.weight_diff import (
    compare_checkpoints,
    decode_tensor_chunk,
    infer_canonical_component,
)
from jsonschema import Draft202012Validator


def _assert_report_matches_shared_schema(
    report: dict[str, Any], schema_name: str
) -> None:
    serialized = json.dumps(report, allow_nan=False)
    round_tripped = json.loads(serialized)
    assert round_tripped == report

    repository_root = Path(__file__).resolve().parents[2]
    schema_path = repository_root / "packages/shared/schemas" / schema_name
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(round_tripped),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    assert not errors, "\n".join(
        f"{list(error.absolute_path)}: {error.message}" for error in errors
    )


def _encode(dtype: str, values: list[float | int]) -> bytes:
    if dtype == "F32":
        return struct.pack("<" + "f" * len(values), *values)
    if dtype == "F16":
        return struct.pack("<" + "e" * len(values), *values)
    if dtype == "BF16":
        source = (
            torch.tensor(values, dtype=torch.float32)
            .to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
        )
        return source.astype("<u2", copy=False).tobytes()
    if dtype == "I8":
        return struct.pack("<" + "b" * len(values), *values)
    if dtype == "U8":
        return struct.pack("<" + "B" * len(values), *values)
    if dtype == "I16":
        return struct.pack("<" + "h" * len(values), *values)
    if dtype == "F64":
        return struct.pack("<" + "d" * len(values), *values)
    raise ValueError(dtype)


def _write_shard(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = bytearray()
    header: dict[str, Any] = {}
    for name, dtype, shape, raw in tensors:
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


def _write_sharded_model(
    root: Path,
    shard_map: dict[str, list[tuple[str, str, list[int], bytes]]],
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "gpt2", "n_layer": 2, "n_head": 2, "n_embd": 4}),
        encoding="utf-8",
    )
    weight_map: dict[str, str] = {}
    for filename, tensors in shard_map.items():
        _write_shard(root / filename, tensors)
        for name, _, _, _ in tensors:
            weight_map[name] = filename
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return root


def test_two_way_metrics_match_hand_computation(tmp_path: Path) -> None:
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    name = "transformer.h.0.mlp.c_fc.weight"
    _write_shard(base, [(name, "F32", [3], _encode("F32", [1, 2, 3]))])
    _write_shard(target, [(name, "F32", [3], _encode("F32", [1, 4, 2]))])

    report = compare_checkpoints(base, target)
    _assert_report_matches_shared_schema(report, "weight-diff-report.v1.schema.json")

    row = report["tensors"][0]
    metrics = row["metrics"]
    assert report["schemaVersion"] == "1.0"
    assert report["operation"] == "weight-diff"
    assert report["summary"]["matchedTensorCount"] == 1
    assert report["summary"]["matchedElementCount"] == 3
    assert row["status"] == "matched"
    assert metrics["baseL2"] == pytest.approx(math.sqrt(14))
    assert metrics["targetL2"] == pytest.approx(math.sqrt(21))
    assert metrics["deltaL2"] == pytest.approx(math.sqrt(5))
    assert metrics["relativeL2Delta"] == pytest.approx(math.sqrt(5 / 14))
    assert metrics["cosineSimilarity"] == pytest.approx(15 / math.sqrt(14 * 21))
    assert metrics["maxAbsDelta"] == 2
    assert metrics["meanAbsDelta"] == pytest.approx(1)
    assert metrics["changedFraction"] == pytest.approx(2 / 3)
    assert row["noiseFloorUsed"] == 1e-6


def test_global_tensor_has_explicit_null_layer_index(tmp_path: Path) -> None:
    name = "lm_head.weight"
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_shard(base, [(name, "F32", [2], _encode("F32", [1, 2]))])
    _write_shard(target, [(name, "F32", [2], _encode("F32", [2, 1]))])

    report = compare_checkpoints(base, target)

    _assert_report_matches_shared_schema(report, "weight-diff-report.v1.schema.json")
    assert report["tensors"][0]["layerIndex"] is None
    assert report["tensors"][0]["component"] == "lm_head"


def test_bf16_decode_matches_torch_edge_values_exactly() -> None:
    words = np.array(
        [0x0000, 0x8000, 0x0001, 0x007F, 0x3F80, 0xC000, 0x7F7F, 0x7F80, 0x7FC1],
        dtype="<u2",
    )
    expected = (
        torch.from_numpy(words.copy()).view(torch.bfloat16).to(torch.float32).numpy()
    )

    actual = decode_tensor_chunk(words.tobytes(), "BF16")

    np.testing.assert_equal(actual, expected)
    assert np.signbit(actual[1])
    assert actual[2] > 0
    assert math.isinf(float(actual[7]))
    assert math.isnan(float(actual[8]))


def test_f16_decode_matches_torch_including_special_values() -> None:
    source = torch.tensor(
        [0.0, -0.0, 0.00006103515625, 1.5, -2.25, 65504.0, float("inf"), float("nan")],
        dtype=torch.float16,
    )
    expected = source.to(torch.float32).numpy()

    actual = decode_tensor_chunk(
        source.view(torch.uint16).numpy().astype("<u2").tobytes(), "F16"
    )

    np.testing.assert_equal(actual, expected)
    assert np.signbit(actual[1])
    assert math.isinf(float(actual[6]))
    assert math.isnan(float(actual[7]))


def test_re_sharding_does_not_change_name_based_results(tmp_path: Path) -> None:
    t1 = ("transformer.h.0.mlp.c_fc.weight", "F32", [2], _encode("F32", [1, 2]))
    t2 = ("transformer.h.1.attn.c_attn.weight", "F32", [2], _encode("F32", [3, 4]))
    t3 = ("transformer.h.1.mlp.c_proj.weight", "F32", [2], _encode("F32", [5, 6]))
    base = _write_sharded_model(
        tmp_path / "base", {"a.safetensors": [t1, t2], "b.safetensors": [t3]}
    )
    target = _write_sharded_model(
        tmp_path / "target", {"x.safetensors": [t1], "y.safetensors": [t2, t3]}
    )

    report = compare_checkpoints(base, target)

    assert [row["name"] for row in report["tensors"]] == sorted([t1[0], t2[0], t3[0]])
    assert all(row["status"] == "matched" for row in report["tensors"])
    assert all(row["metrics"]["deltaL2"] == 0 for row in report["tensors"])
    assert report["sources"]["base"]["shardCount"] == 2
    assert report["sources"]["target"]["shardCount"] == 2


def test_filters_choose_layer_component_and_glob_before_payload_accounting(
    tmp_path: Path,
) -> None:
    first = ("transformer.h.0.mlp.c_fc.weight", "F32", [2], _encode("F32", [1, 2]))
    second = ("transformer.h.1.attn.c_attn.weight", "F32", [2], _encode("F32", [2, 3]))
    base = _write_sharded_model(
        tmp_path / "base", {"model.safetensors": [first, second]}
    )
    target = _write_sharded_model(
        tmp_path / "target", {"model.safetensors": [first, second]}
    )

    report = compare_checkpoints(
        base,
        target,
        layers=[1],
        components=["attn_qkv"],
        tensor_patterns=["*.attn.c_attn.weight"],
    )

    assert [row["name"] for row in report["tensors"]] == [second[0]]
    assert report["limitsApplied"]["selectedTensorCount"] == 1
    assert report["tensors"][0]["layerIndex"] == 1
    assert report["tensors"][0]["component"] == "attn_qkv"


def test_vocab_resize_uses_common_rows_and_records_added_rows(tmp_path: Path) -> None:
    name = "model.embed_tokens.weight"
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_shard(base, [(name, "F32", [2, 2], _encode("F32", [1, 2, 3, 4]))])
    _write_shard(target, [(name, "F32", [3, 2], _encode("F32", [1, 2, 3, 4, 9, 9]))])

    report = compare_checkpoints(base, target)

    row = report["tensors"][0]
    assert row["status"] == "vocabResized"
    assert row["addedRowsBase"] == 0
    assert row["addedRowsTarget"] == 1
    assert row["metrics"]["deltaL2"] == 0
    assert row["metrics"]["changedFraction"] == 0
    assert report["summary"]["vocabResizedTensorCount"] == 1


def test_shape_mismatch_missing_unsupported_and_nonfinite_are_structured(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_shard(
        base,
        [
            ("same_name", "F32", [2, 2], _encode("F32", [1, 2, 3, 4])),
            ("integer", "I8", [2], _encode("I8", [1, 2])),
            ("bad_values", "F32", [2], _encode("F32", [1, float("inf")])),
            ("left_only", "F32", [1], _encode("F32", [1])),
        ],
    )
    _write_shard(
        target,
        [
            ("same_name", "F32", [2, 3], _encode("F32", [1, 2, 3, 4, 5, 6])),
            ("integer", "I8", [2], _encode("I8", [3, 4])),
            ("bad_values", "F32", [2], _encode("F32", [1, 2])),
            ("right_only", "F32", [1], _encode("F32", [2])),
        ],
    )

    report = compare_checkpoints(base, target)
    by_name = {row["name"]: row for row in report["tensors"]}

    assert by_name["same_name"]["status"] == "shapeMismatch"
    assert "metrics" not in by_name["same_name"]
    assert by_name["integer"]["status"] == "skippedUnsupportedDtype"
    assert "metrics" not in by_name["integer"]
    assert by_name["bad_values"]["status"] == "skippedNonFiniteValues"
    assert "metrics" not in by_name["bad_values"]
    assert by_name["left_only"]["status"] == "missingInTarget"
    assert by_name["right_only"]["status"] == "missingInBase"
    assert report["summary"]["skippedUnsupportedDtypeCount"] == 1
    assert report["summary"]["skippedNonFiniteValuesCount"] == 1
    assert all(
        math.isfinite(value)
        for row in report["tensors"]
        for value in row.get("metrics", {}).values()
        if isinstance(value, (int, float))
    )


def test_known_non_analysis_dtypes_are_skipped_but_unknown_dtypes_reject_the_header(
    tmp_path: Path,
) -> None:
    known_unsupported = [
        ("integer_i8", "I8", [1], _encode("I8", [1])),
        ("unsigned_u8", "U8", [1], _encode("U8", [1])),
        ("integer_i16", "I16", [1], _encode("I16", [1])),
        ("float64", "F64", [1], _encode("F64", [1.0])),
    ]
    base = _write_sharded_model(
        tmp_path / "base", {"model.safetensors": known_unsupported}
    )
    target = _write_sharded_model(
        tmp_path / "target", {"model.safetensors": known_unsupported}
    )

    report = compare_checkpoints(base, target)

    assert len(report["tensors"]) == len(known_unsupported)
    assert {row["status"] for row in report["tensors"]} == {"skippedUnsupportedDtype"}
    assert report["summary"]["skippedUnsupportedDtypeCount"] == len(known_unsupported)

    unknown = tmp_path / "unknown.safetensors"
    _write_shard(unknown, [("unknown", "F128", [1], b"\x00" * 4)])
    with pytest.raises(EngineError) as invalid_header:
        compare_checkpoints(unknown, unknown)
    assert invalid_header.value.code == "TENSOR_INVALID"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("model.layers.2.self_attn.q_proj.weight", (2, "attn_q")),
        ("model.layers.3.mlp.gate_proj.weight", (3, "mlp_gate")),
        ("gpt_neox.layers.4.attention.query_key_value.weight", (4, "attn_qkv")),
        ("transformer.h.0.attn.q_attn.weight", (0, "attn_q")),
        ("transformer.h.0.attn.qkv.weight", (0, "attn_qkv")),
        ("transformer.layer.0.attn.q_attn.weight", (0, "attn_q")),
        ("transformer.blocks.0.attn.qkv.weight", (0, "attn_qkv")),
        ("transformer.block.0.attn.qkv.weight", (0, "attn_qkv")),
        ("model.layers.0.q_proj.weight", (0, "other")),
        ("model.layers.0.qkv_proj.weight", (0, "other")),
        ("model.layers.0.mlp.w1.weight", (0, "mlp")),
        ("model.layers.0.mlp.w2.weight", (0, "mlp")),
        ("lm_head.weight", (None, "lm_head")),
        ("model.output_projection.weight", (None, "lm_head")),
        ("unrecognized.weight", (None, "other")),
    ],
)
def test_canonical_component_mapping(
    name: str, expected: tuple[int | None, str]
) -> None:
    assert infer_canonical_component(name) == expected


def test_filter_regex_validation_and_resource_ceiling(tmp_path: Path) -> None:
    tensor = ("transformer.h.0.mlp.c_fc.weight", "F32", [2], _encode("F32", [1, 2]))
    base = _write_sharded_model(tmp_path / "base", {"model.safetensors": [tensor]})
    target = _write_sharded_model(tmp_path / "target", {"model.safetensors": [tensor]})

    with pytest.raises(EngineError, match="invalid regular expression"):
        compare_checkpoints(base, target, tensor_patterns=["regex:["])
    with pytest.raises(EngineError) as limit:
        compare_checkpoints(base, target, limits={"maxTensorBytes": 4})
    assert limit.value.code == "MODEL_TOO_LARGE"
    assert limit.value.details["maxTensorBytes"] == 4

    with pytest.raises(EngineError) as too_many_patterns:
        compare_checkpoints(base, target, tensor_patterns=["missing"] * 257)
    assert too_many_patterns.value.code == "INVALID_REQUEST"
    assert too_many_patterns.value.details["maxTensorPatterns"] == 256

    with pytest.raises(EngineError) as long_pattern:
        compare_checkpoints(base, target, tensor_patterns=["x" * 4097])
    assert long_pattern.value.code == "INVALID_REQUEST"
    assert long_pattern.value.details["maxPatternLength"] == 4096


def test_regex_catastrophic_backtracking_hits_timeout_limit(tmp_path: Path) -> None:
    name = "a" * 256 + "!"
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_shard(base, [(name, "F32", [1], _encode("F32", [1]))])
    _write_shard(target, [(name, "F32", [1], _encode("F32", [2]))])

    started = time.monotonic()
    with pytest.raises(EngineError) as timed_out:
        compare_checkpoints(base, target, tensor_patterns=["regex:(a|aa)+$"])

    assert timed_out.value.code == "OPERATION_TIMEOUT"
    assert time.monotonic() - started < 1


def test_index_path_traversal_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "unsafe"
    root.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "../outside.safetensors"}}), encoding="utf-8"
    )

    with pytest.raises(EngineError) as traversal:
        compare_checkpoints(root, root)
    assert traversal.value.code == "MODEL_INVALID"
    assert "escapes" in traversal.value.message


def test_remote_range_fetches_selected_tensor_bytes_only(tmp_path: Path) -> None:
    selected_name = "transformer.h.1.mlp.c_fc.weight"
    unselected_name = "transformer.h.0.mlp.c_fc.weight"
    remote_file = tmp_path / "model.safetensors"
    _write_shard(
        remote_file,
        [
            (unselected_name, "F32", [1], _encode("F32", [11])),
            (selected_name, "F32", [1], _encode("F32", [21])),
        ],
    )
    body = remote_file.read_bytes()
    header_length = struct.unpack("<Q", body[:8])[0]
    header = json.loads(body[8 : 8 + header_length])
    data_start = 8 + header_length
    chosen_start, chosen_end = header[selected_name]["data_offsets"]
    excluded_start, excluded_end = header[unselected_name]["data_offsets"]
    payload_ranges: list[tuple[int, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/config.json":
                payload = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path != "/model.safetensors":
                self.send_error(404)
                return
            range_value = self.headers.get("Range")
            if not range_value:
                self.send_error(400, "Range required")
                return
            left, right = range_value.removeprefix("bytes=").split("-")
            start, end = int(left), int(right) + 1
            if start >= data_start:
                payload_ranges.append((start, end))
            payload = body[start:end]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        base = tmp_path / "base.safetensors"
        _write_shard(
            base,
            [
                (unselected_name, "F32", [1], _encode("F32", [11])),
                (selected_name, "F32", [1], _encode("F32", [20])),
            ],
        )
        report = compare_checkpoints(base, url, layers=[1])
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    selected_range = (data_start + chosen_start, data_start + chosen_end)
    unselected_range = (data_start + excluded_start, data_start + excluded_end)
    assert selected_range in payload_ranges
    assert unselected_range not in payload_ranges
    assert report["limitsApplied"]["bytesRead"] > 0
    assert report["tensors"][0]["name"] == selected_name
    assert report["tensors"][0]["metrics"]["deltaL2"] == 1


def test_remote_reader_rejects_servers_that_ignore_range_requests(
    tmp_path: Path,
) -> None:
    remote_file = tmp_path / "model.safetensors"
    _write_shard(remote_file, [("weight", "F32", [1], _encode("F32", [1]))])
    body = remote_file.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        with pytest.raises(EngineError) as range_error:
            compare_checkpoints(url, url)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert range_error.value.code == "REMOTE_FETCH_FAILED"


def test_remote_byte_budget_fails_before_payload_download(tmp_path: Path) -> None:
    name = "weight"
    local = tmp_path / "local.safetensors"
    remote = tmp_path / "remote.safetensors"
    _write_shard(local, [(name, "F32", [1], _encode("F32", [1]))])
    _write_shard(remote, [(name, "F32", [1], _encode("F32", [2]))])
    body = remote.read_bytes()
    requested: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested.append(self.headers.get("Range", ""))
            match = self.headers.get("Range", "").removeprefix("bytes=")
            if not match or match == self.headers.get("Range", ""):
                self.send_error(400)
                return
            start, inclusive_end = map(int, match.split("-"))
            payload = body[start : inclusive_end + 1]
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{inclusive_end}/{len(body)}"
            )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/remote.safetensors"
        with pytest.raises(EngineError) as budget_error:
            compare_checkpoints(local, url, max_remote_bytes=8)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert budget_error.value.code == "MODEL_TOO_LARGE"
    assert requested == ["bytes=0-7"]


def test_remote_oversized_header_is_rejected_after_only_eight_bytes(
    tmp_path: Path,
) -> None:
    local = tmp_path / "local.safetensors"
    _write_shard(local, [("weight", "F32", [1], _encode("F32", [1]))])
    header_size = 16 * 1024**2 + 1
    body = struct.pack("<Q", header_size)
    declared_file_size = 8 + header_size + 1
    requested: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            range_header = self.headers.get("Range", "")
            requested.append(range_header)
            start, inclusive_end = map(
                int, range_header.removeprefix("bytes=").split("-")
            )
            payload = body[start : inclusive_end + 1]
            self.send_response(206)
            self.send_header(
                "Content-Range",
                f"bytes {start}-{inclusive_end}/{declared_file_size}",
            )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/remote.safetensors"
        with pytest.raises(EngineError) as header_error:
            compare_checkpoints(local, url)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert header_error.value.code == "MODEL_TOO_LARGE"
    assert requested == ["bytes=0-7"]


def test_remote_large_q_projection_header_hits_head_cap_without_payload_fetch(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    heads = 100_000
    configuration = {
        "model_type": "llama",
        "hidden_size": heads,
        "num_attention_heads": heads,
        "num_key_value_heads": 1,
        "head_dim": 1,
    }
    config_body = json.dumps(configuration, separators=(",", ":")).encode()
    header_body = json.dumps(
        {
            name: {
                "dtype": "F32",
                "shape": [heads, 1],
                "data_offsets": [0, heads * 4],
            }
        },
        separators=(",", ":"),
    ).encode()
    header_body += b" " * ((8 - len(header_body) % 8) % 8)
    metadata = struct.pack("<Q", len(header_body)) + header_body
    total_file_size = len(metadata) + heads * 4
    payload_ranges: list[tuple[int, int]] = []
    metadata_ranges: list[tuple[int, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/config.json":
                self.send_response(200)
                self.send_header("Content-Length", str(len(config_body)))
                self.end_headers()
                self.wfile.write(config_body)
                return
            range_header = self.headers.get("Range", "")
            start, inclusive_end = map(
                int, range_header.removeprefix("bytes=").split("-")
            )
            end = inclusive_end + 1
            if end <= len(metadata):
                metadata_ranges.append((start, end))
                body = metadata[start:end]
            else:
                payload_ranges.append((start, end))
                self.send_error(500, "Unexpected model payload request")
                return
            self.send_response(206)
            self.send_header(
                "Content-Range", f"bytes {start}-{inclusive_end}/{total_file_size}"
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        started = time.monotonic()
        with pytest.raises(EngineError) as head_error:
            compare_checkpoints(url, url, include_heads=True)
        elapsed = time.monotonic() - started
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert head_error.value.code == "MODEL_TOO_LARGE"
    assert elapsed < 1
    assert payload_ranges == []
    assert metadata_ranges


def test_diff_head_slices_use_checked_config_dimensions(tmp_path: Path) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    configuration = {
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 8,
    }
    base = _write_sharded_model(
        tmp_path / "base",
        {
            "model.safetensors": [(name, "F32", [4, 4], _encode("F32", [0] * 16))],
        },
    )
    target = _write_sharded_model(
        tmp_path / "target",
        {
            "model.safetensors": [(name, "F32", [4, 4], _encode("F32", [1] * 16))],
        },
    )
    (base / "config.json").write_text(json.dumps(configuration), encoding="utf-8")
    (target / "config.json").write_text(json.dumps(configuration), encoding="utf-8")

    report = compare_checkpoints(base, target, include_heads=True)

    _assert_report_matches_shared_schema(report, "weight-diff-report.v1.schema.json")
    q_slices = [item for item in report["headSlices"] if item["tensorName"] == name]
    assert [item["headIndex"] for item in q_slices] == [0, 1]
    assert report["limitsApplied"]["maxHeadSlices"] == 25_000
    assert all(item["component"] == "attn_q" for item in q_slices)
    assert all(
        item["metrics"]["deltaL2"] == pytest.approx(math.sqrt(8)) for item in q_slices
    )


def test_head_slices_are_skipped_when_config_layouts_differ_but_metrics_remain(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    base_configuration = {
        "model_type": "llama",
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
    }
    target_configuration = {
        "model_type": "llama",
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 1,
    }
    base = _write_sharded_model(
        tmp_path / "base",
        {"model.safetensors": [(name, "F32", [4, 4], _encode("F32", [0] * 16))]},
    )
    target = _write_sharded_model(
        tmp_path / "target",
        {"model.safetensors": [(name, "F32", [4, 4], _encode("F32", [1] * 16))]},
    )
    (base / "config.json").write_text(json.dumps(base_configuration), encoding="utf-8")
    (target / "config.json").write_text(
        json.dumps(target_configuration), encoding="utf-8"
    )

    report = compare_checkpoints(base, target, include_heads=True)

    _assert_report_matches_shared_schema(report, "weight-diff-report.v1.schema.json")
    assert report["headSlices"] == []
    row = report["tensors"][0]
    assert row["status"] == "matched"
    assert row["metrics"]["deltaL2"] == pytest.approx(4)
    warning = next(
        item for item in report["warnings"] if item["code"] == "head_layout_mismatch"
    )
    assert "(query_heads, key_value_heads, head_dim)" in warning["message"]


def test_head_slices_are_skipped_when_a_config_layout_is_incomplete(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    base_configuration = {
        "model_type": "llama",
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
    }
    base = _write_sharded_model(
        tmp_path / "base",
        {"model.safetensors": [(name, "F32", [4, 4], _encode("F32", [0] * 16))]},
    )
    target = _write_sharded_model(
        tmp_path / "target",
        {"model.safetensors": [(name, "F32", [4, 4], _encode("F32", [1] * 16))]},
    )
    (base / "config.json").write_text(json.dumps(base_configuration), encoding="utf-8")
    (target / "config.json").write_text(
        json.dumps({"model_type": "llama"}), encoding="utf-8"
    )

    report = compare_checkpoints(base, target, include_heads=True)

    _assert_report_matches_shared_schema(report, "weight-diff-report.v1.schema.json")
    assert report["headSlices"] == []
    assert report["tensors"][0]["status"] == "matched"
    assert "metrics" in report["tensors"][0]
    assert any(item["code"] == "head_layout_unavailable" for item in report["warnings"])


def test_huge_config_head_count_on_small_tensor_is_rejected(tmp_path: Path) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    heads = 4097
    configuration = {
        "model_type": "llama",
        "hidden_size": heads,
        "num_attention_heads": heads,
        "num_key_value_heads": 1,
        "head_dim": 1,
    }
    base = _write_sharded_model(
        tmp_path / "base",
        {"model.safetensors": [(name, "F32", [heads, 1], b"\x00" * (heads * 4))]},
    )
    target = _write_sharded_model(
        tmp_path / "target",
        {"model.safetensors": [(name, "F32", [heads, 1], b"\x00" * (heads * 4))]},
    )
    (base / "config.json").write_text(json.dumps(configuration), encoding="utf-8")
    (target / "config.json").write_text(json.dumps(configuration), encoding="utf-8")

    started = time.monotonic()
    with pytest.raises(EngineError) as over_cap:
        compare_checkpoints(base, target, include_heads=True)

    assert over_cap.value.code == "MODEL_TOO_LARGE"
    assert time.monotonic() - started < 1


def test_total_head_slice_cap_rejects_many_small_tensors_before_unbounded_work(
    tmp_path: Path,
) -> None:
    heads = 4096
    configuration = {
        "model_type": "llama",
        "hidden_size": heads,
        "num_attention_heads": heads,
        "num_key_value_heads": 1,
        "head_dim": 1,
    }
    tensors = [
        (
            f"model.layers.{layer}.self_attn.q_proj.weight",
            "F32",
            [heads, 1],
            b"\x00" * (heads * 4),
        )
        for layer in range(25)
    ]
    base = _write_sharded_model(tmp_path / "base", {"model.safetensors": tensors})
    target = _write_sharded_model(tmp_path / "target", {"model.safetensors": tensors})
    (base / "config.json").write_text(json.dumps(configuration), encoding="utf-8")
    (target / "config.json").write_text(json.dumps(configuration), encoding="utf-8")

    started = time.monotonic()
    with pytest.raises(EngineError) as over_cap:
        compare_checkpoints(base, target, include_heads=True)

    assert over_cap.value.code == "MODEL_TOO_LARGE"
    assert time.monotonic() - started < 1
