from __future__ import annotations

import http.server
import json
import socketserver
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Self
from urllib.request import Request

import pytest
from alter_engine import metadata_reader
from alter_engine.errors import EngineError
from alter_engine.metadata_reader import (
    inspect_model_metadata,
    inspect_remote_model_metadata,
)
from alter_engine.runtime_limits import load_runtime_limits, model_metadata_limits
from test_safetensors import f32, write_safetensors


def create_model(root: Path, model_type: str = "llama") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": model_type,
        "num_hidden_layers": 3,
        "hidden_size": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 32,
        "vocab_size": 100,
        "torch_dtype": "float16",
    }), encoding="utf-8")
    write_safetensors(root / "model.safetensors", [
        ("model.layers.0.attn.weight", "F16", [2], b"\0" * 4),
        ("model.layers.0.mlp.weight", "F32", [2], f32(1, 2)),
    ])
    return root


def write_index(root: Path, weight_map: dict[str, str]) -> None:
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def test_runtime_limits_loader_reads_the_canonical_versioned_values() -> None:
    root = Path(__file__).resolve().parents[2]
    canonical = json.loads((root / "packages/shared/src/runtime-limits.v1.json").read_text(encoding="utf-8"))
    packaged = json.loads((root / "packages/engine/src/alter_engine/runtime-limits.v1.json").read_text(encoding="utf-8"))
    assert load_runtime_limits() == canonical == packaged
    assert load_runtime_limits()["maxHeaderBytes"] == 16 * 1024 * 1024
    assert load_runtime_limits()["maxTotalHeaderBytes"] == 32 * 1024 * 1024
    assert load_runtime_limits()["modelMetadata"] == {
        "browser": {"maxShards": 64, "maxTensors": 100_000},
        "native": {"maxShards": 128, "maxTensors": 50_000},
    }
    assert metadata_reader.MAX_SHARDS == load_runtime_limits()["modelMetadata"]["native"]["maxShards"]
    assert metadata_reader.MAX_TENSORS == load_runtime_limits()["modelMetadata"]["native"]["maxTensors"]
    assert model_metadata_limits("browser") == {"maxShards": 64, "maxTensors": 100_000}
    assert model_metadata_limits("native") == {"maxShards": 128, "maxTensors": 50_000}


def test_metadata_reader_shared_limits_are_hard_ceilings(tmp_path: Path) -> None:
    model = create_model(tmp_path / "model")
    limits = load_runtime_limits()
    for kwargs in (
        {"max_header_bytes": limits["maxHeaderBytes"] + 1},
        {"max_total_header_bytes": limits["maxTotalHeaderBytes"] + 1},
        {"max_config_bytes": limits["maxConfigJsonBytes"] + 1},
    ):
        with pytest.raises(EngineError, match="cannot exceed the shared runtime limit v1 ceiling"):
            inspect_model_metadata(model, **kwargs)

    for kwargs in (
        {"max_shards": metadata_reader.MAX_SHARDS + 1},
        {"max_tensors": metadata_reader.MAX_TENSORS + 1},
    ):
        with pytest.raises(EngineError, match="cannot exceed the native parser cap"):
            inspect_model_metadata(model, **kwargs)

    def should_not_open(_request: Request, **_kwargs: object) -> _FakeResponse:
        pytest.fail("shared limit overrides must be rejected before network access")

    for kwargs in (
        {"max_header_bytes": limits["maxHeaderBytes"] + 1},
        {"max_total_header_bytes": limits["maxTotalHeaderBytes"] + 1},
        {"max_config_bytes": limits["maxConfigJsonBytes"] + 1},
        {"max_operation_ms": limits["maxOperationMs"] + 1},
    ):
        with pytest.raises(EngineError, match="cannot exceed the shared runtime limit v1 ceiling"):
            inspect_remote_model_metadata("https://example.test/model/config.json", opener=should_not_open, **kwargs)
    for kwargs in (
        {"max_shards": metadata_reader.MAX_SHARDS + 1},
        {"max_tensors": metadata_reader.MAX_TENSORS + 1},
    ):
        with pytest.raises(EngineError, match="cannot exceed the native parser cap"):
            inspect_remote_model_metadata("https://example.test/model/config.json", opener=should_not_open, **kwargs)


def test_native_metadata_reader_keeps_its_own_configured_shard_and_tensor_caps() -> None:
    assert metadata_reader.MAX_SHARDS == 128
    assert metadata_reader.MAX_TENSORS == 50_000


def test_default_remote_reader_validates_all_numeric_limits_before_spawning(monkeypatch: pytest.MonkeyPatch) -> None:
    limits = load_runtime_limits()

    def should_not_spawn(*_args: object, **_kwargs: object) -> subprocess.Popen[bytes]:
        pytest.fail("invalid limits must be rejected before starting a worker")

    monkeypatch.setattr(metadata_reader.subprocess, "Popen", should_not_spawn)
    invalid_cases = (
        {"max_shards": 0},
        {"max_tensors": False},
        {"max_shards": metadata_reader.MAX_SHARDS + 1},
        {"max_tensors": metadata_reader.MAX_TENSORS + 1},
        {"max_header_bytes": limits["maxHeaderBytes"] + 1},
        {"max_total_header_bytes": limits["maxTotalHeaderBytes"] + 1},
        {"max_config_bytes": limits["maxConfigJsonBytes"] + 1},
        {"max_operation_ms": limits["maxOperationMs"] + 1},
    )
    for override in invalid_cases:
        with pytest.raises(EngineError) as error:
            inspect_remote_model_metadata("https://example.test/model/config.json", **override)
        assert error.value.code == "INVALID_REQUEST"


def test_metadata_report_counts_dtypes_and_reports_grouped_query_attention(tmp_path: Path) -> None:
    model = create_model(tmp_path / "model")
    report = inspect_model_metadata(model)
    assert report["schemaVersion"] == "1.0"
    assert report["layerCount"] == 3
    assert report["attentionLayout"] == {"queryHeads": 4, "kvHeads": 2, "headDim": 4}
    assert report["parameterCount"] == 4
    assert report["bytesByDType"] == {"F16": 4, "F32": 8}
    assert report["tensorBytes"] == 12
    assert report["supportStatus"] == "not-yet-supported"
    assert [item["scope"] for item in report["files"]] == ["config", "header"]
    assert all(len(item["sha256"]) == 64 for item in report["files"])
    assert "payload bytes were not read or hashed" in " ".join(report["warnings"])


def test_unknown_model_type_is_a_non_crashing_unsupported_report(tmp_path: Path) -> None:
    model = create_model(tmp_path / "model", "future-arch")
    report = inspect_model_metadata(model)
    assert report["spec"]["familyId"] == "unknown"
    assert report["supportStatus"] == "not-yet-supported"
    assert "future-arch is not recognized" in " ".join(report["warnings"])


def test_shard_index_is_hashed_and_shard_and_tensor_caps_are_configurable(tmp_path: Path) -> None:
    model = tmp_path / "sharded"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 1, "n_head": 2, "n_embd": 4}), encoding="utf-8")
    write_safetensors(model / "part-1.safetensors", [("a", "F32", [1], f32(1))])
    write_safetensors(model / "part-2.safetensors", [("b", "F16", [1], b"\0\0")])
    write_index(model, {"a": "part-1.safetensors", "b": "part-2.safetensors"})
    report = inspect_model_metadata(model)
    assert report["supportStatus"] == "supported"
    assert report["attentionLayout"] == {"queryHeads": 2, "kvHeads": 2, "headDim": 2}
    assert report["tensorCount"] == 2
    assert report["files"][1]["name"] == "model.safetensors.index.json"
    assert report["files"][1]["scope"] == "full"
    with pytest.raises(EngineError, match="shard limit"):
        inspect_model_metadata(model, max_shards=1)
    with pytest.raises(EngineError, match="tensor limit"):
        inspect_model_metadata(model, max_tensors=1)


def test_missing_shard_index_and_missing_or_malformed_config_are_rejected(tmp_path: Path) -> None:
    model = tmp_path / "missing-index"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    write_safetensors(model / "part-1.safetensors", [("a", "F32", [1], f32(1))])
    write_safetensors(model / "part-2.safetensors", [("b", "F32", [1], f32(2))])
    with pytest.raises(EngineError, match="model.safetensors.index.json"):
        inspect_model_metadata(model)
    (model / "model.safetensors.index.json").write_text('{"weight_map":{"a":"part-1.safetensors","b":"part-2.safetensors"}}', encoding="utf-8")
    (model / "config.json").write_text('{"model_type":"gpt2","model_type":"bert"}', encoding="utf-8")
    with pytest.raises(EngineError, match="duplicate keys"):
        inspect_model_metadata(model)


@pytest.mark.parametrize("case", ["truncated", "oversized", "out-of-bounds", "overlap", "shape-dtype"])
def test_metadata_reader_rejects_malformed_safetensors_headers(tmp_path: Path, case: str) -> None:
    model = tmp_path / case
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
    target = model / "model.safetensors"
    if case == "truncated":
        target.write_bytes(b"\x01\x02\x03")
    elif case == "overlap":
        header = json.dumps({
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }, separators=(",", ":")).encode()
        target.write_bytes(struct.pack("<Q", len(header)) + header + f32(1, 2, 3))
    elif case == "shape-dtype":
        header = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, separators=(",", ":")).encode()
        target.write_bytes(struct.pack("<Q", len(header)) + header + f32(1))
    elif case == "out-of-bounds":
        header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}}, separators=(",", ":")).encode()
        target.write_bytes(struct.pack("<Q", len(header)) + header + f32(1))
    else:
        write_safetensors(target, [("a", "F32", [1], f32(1))])
    if case == "oversized":
        with pytest.raises(EngineError, match="header length"):
            inspect_model_metadata(model, max_header_bytes=1)
    else:
        with pytest.raises(EngineError):
            inspect_model_metadata(model)


class _FakeResponse:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self._body = body
        self._offset = 0
        self.headers = headers or {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def getcode(self) -> int:
        return self.status

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._body) - self._offset
        result = self._body[self._offset : self._offset + size]
        self._offset += len(result)
        return result

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)


def test_remote_reader_uses_range_requests_and_reads_no_weight_payload() -> None:
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}, separators=(",", ":")).encode()
    prefix = struct.pack("<Q", len(header))
    model_bytes = prefix + header + b"\0" * 4
    config_bytes = json.dumps({"model_type": "mistral", "num_hidden_layers": 2, "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4}).encode()
    calls: list[tuple[str, str | None]] = []

    def opener(request: Request, timeout: int = 15) -> _FakeResponse:
        del timeout
        url = request.full_url
        range_header = request.get_header("Range")
        calls.append((url, range_header))
        if url.endswith("config.json"):
            return _FakeResponse(200, config_bytes, {"Content-Length": str(len(config_bytes))})
        if url.endswith("model.safetensors.index.json"):
            return _FakeResponse(404, b"")
        assert range_header is not None
        start_text, end_text = range_header.removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        return _FakeResponse(206, model_bytes[start : end + 1], {"Content-Range": f"bytes {start}-{end}/{len(model_bytes)}"})

    report = inspect_remote_model_metadata("https://example.test/model/config.json", opener=opener)
    assert report["attentionLayout"] == {"queryHeads": 2, "kvHeads": 1, "headDim": 4}
    assert report["bytesByDType"] == {"BF16": 4}
    weight_calls = [(url, value) for url, value in calls if url.endswith("model.safetensors")]
    assert [value for _, value in weight_calls] == ["bytes=0-7", f"bytes=8-{7 + len(header)}"]
    assert sum(int(value[6:].split("-")[1]) - int(value[6:].split("-")[0]) + 1 for _, value in weight_calls if value) == 8 + len(header)


class _SlowDripResponse(_FakeResponse):
    def __init__(self, status: int, body: bytes, headers: dict[str, str], *, interval_seconds: float) -> None:
        super().__init__(status, body, headers)
        self.interval_seconds = interval_seconds
        self.read_timeout: float | None = None

    def settimeout(self, timeout: float) -> None:
        self.read_timeout = timeout

    def read1(self, size: int = -1) -> bytes:
        del size
        if self._offset >= len(self._body):
            return b""
        timeout = self.read_timeout
        assert timeout is not None, "the reader must apply the remaining absolute deadline to each read"
        wait = min(timeout, self.interval_seconds)
        time.sleep(wait)
        if self.interval_seconds >= timeout:
            raise TimeoutError("simulated socket read timed out at the absolute deadline")
        result = self._body[self._offset : self._offset + 1]
        self._offset += len(result)
        return result


def test_remote_reader_enforces_absolute_deadline_during_slow_drip_range_reads() -> None:
    header = json.dumps({"weight": {"dtype": "F32", "shape": [64], "data_offsets": [0, 256]}}, separators=(",", ":")).encode()
    model_bytes = struct.pack("<Q", len(header)) + header + b"\0" * 256
    config_bytes = json.dumps({"model_type": "gpt2"}).encode()

    def opener(request: Request, timeout: int = 15) -> _FakeResponse:
        del timeout
        url = request.full_url
        if url.endswith("config.json"):
            return _FakeResponse(200, config_bytes, {"Content-Length": str(len(config_bytes))})
        if url.endswith("model.safetensors.index.json"):
            return _FakeResponse(404, b"")
        range_header = request.get_header("Range")
        assert range_header is not None
        start_text, end_text = range_header.removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        return _SlowDripResponse(
            206,
            model_bytes[start : end + 1],
            {"Content-Range": f"bytes {start}-{end}/{len(model_bytes)}"},
            interval_seconds=0.012,
        )

    started = time.monotonic()
    with pytest.raises(EngineError) as error:
        inspect_remote_model_metadata("https://example.test/model/config.json", opener=opener, max_operation_ms=60)
    elapsed = time.monotonic() - started
    assert error.value.code == "OPERATION_TIMEOUT"
    assert elapsed < 0.2


def test_remote_reader_returns_timeout_when_report_finalization_finishes_late(monkeypatch: pytest.MonkeyPatch) -> None:
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, separators=(",", ":")).encode()
    model_bytes = struct.pack("<Q", len(header)) + header + b"\0" * 4
    config_bytes = json.dumps({"model_type": "gpt2"}).encode()
    report_called = False
    original_report = metadata_reader._report

    def opener(request: Request, timeout: int = 15) -> _FakeResponse:
        del timeout
        url = request.full_url
        if url.endswith("config.json"):
            return _FakeResponse(200, config_bytes, {"Content-Length": str(len(config_bytes))})
        if url.endswith("model.safetensors.index.json"):
            return _FakeResponse(404, b"")
        range_header = request.get_header("Range")
        assert range_header is not None
        start_text, end_text = range_header.removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        return _FakeResponse(206, model_bytes[start : end + 1], {"Content-Range": f"bytes {start}-{end}/{len(model_bytes)}"})

    def slow_report(configuration: dict[str, object], config: bytes, rows: list[dict[str, object]], digests: list[dict[str, str]], warnings: list[str]) -> metadata_reader.ModelReport:
        nonlocal report_called
        report_called = True
        time.sleep(0.15)
        return original_report(configuration, config, rows, digests, warnings)

    monkeypatch.setattr(metadata_reader, "_report", slow_report)
    with pytest.raises(EngineError) as error:
        inspect_remote_model_metadata("https://example.test/model/config.json", opener=opener, max_operation_ms=100)
    assert report_called
    assert error.value.code == "OPERATION_TIMEOUT"


def test_default_remote_reader_uses_killable_worker_for_successful_ranges() -> None:
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, separators=(",", ":")).encode()
    model_bytes = struct.pack("<Q", len(header)) + header + b"\0" * 4
    config_bytes = json.dumps({"model_type": "gpt2", "n_layer": 1, "n_head": 2, "n_embd": 4}).encode()
    ranges: list[str] = []

    class ModelHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/model/config.json":
                self.send_response(200)
                self.send_header("Content-Length", str(len(config_bytes)))
                self.end_headers()
                self.wfile.write(config_bytes)
            elif self.path == "/model/model.safetensors.index.json":
                self.send_error(404)
            elif self.path == "/model/model.safetensors":
                value = self.headers.get("Range")
                if value is None:
                    self.send_error(416)
                    return
                ranges.append(value)
                start_text, end_text = value.removeprefix("bytes=").split("-")
                start, end = int(start_text), int(end_text)
                body = model_bytes[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(model_bytes)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        report = inspect_remote_model_metadata(f"http://127.0.0.1:{server.server_address[1]}/model/config.json", max_operation_ms=5_000)
        assert report["supportStatus"] == "supported"
        assert report["tensorCount"] == 1
        assert ranges == ["bytes=0-7", f"bytes=8-{7 + len(header)}"]
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=1.0)


def test_default_remote_reader_kills_child_during_slow_http_header(monkeypatch: pytest.MonkeyPatch) -> None:
    header_started = threading.Event()
    client_disconnected = threading.Event()
    children: list[subprocess.Popen[bytes]] = []

    class SlowHeaderHandler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            request = bytearray()
            while b"\r\n\r\n" not in request:
                chunk = self.request.recv(4096)
                if not chunk:
                    return
                request.extend(chunk)
            try:
                self.request.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                header_started.set()
                for _ in range(300):
                    self.request.sendall(b"x")
                    time.sleep(0.02)
            except OSError:
                client_disconnected.set()

    class SlowHeaderServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    original_popen = metadata_reader.subprocess.Popen

    def record_child(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        child = original_popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(metadata_reader.subprocess, "Popen", record_child)
    with SlowHeaderServer(("127.0.0.1", 0), SlowHeaderHandler) as server:
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        port = server.server_address[1]
        started = time.monotonic()
        try:
            with pytest.raises(EngineError) as error:
                inspect_remote_model_metadata(f"http://127.0.0.1:{port}/config.json", max_operation_ms=1200)
            elapsed = time.monotonic() - started
            assert error.value.code == "OPERATION_TIMEOUT"
            assert header_started.is_set()
            assert len(children) == 1
            assert children[0].poll() is not None
            assert elapsed < 2.5
            assert client_disconnected.wait(1.0)
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=1.0)


def test_remote_reader_rejects_embedded_credentials_before_network_access() -> None:
    def opener(_request: Request, **_kwargs: object) -> _FakeResponse:
        pytest.fail("credentialed URLs must be rejected before opening a connection")

    with pytest.raises(EngineError, match="config_url must be an absolute"):
        inspect_remote_model_metadata("https://user:secret@example.test/model/config.json", opener=opener)
