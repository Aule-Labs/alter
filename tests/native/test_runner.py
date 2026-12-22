from __future__ import annotations

import hashlib
import io
import json
import socket
import struct
from pathlib import Path

import pytest
from alter_engine import runner
from alter_engine.errors import EngineError
from alter_engine.runner import (
    MAX_OPERATION_MS,
    MAX_REQUEST_BYTES,
    handle_request,
    serve_json_lines,
)
from alter_engine.runtime_limits import load_runtime_limits
from test_experiments import basic_spec, create_tiny_gpt2_with_tokenizer
from test_safetensors import create_gpt2_model


def test_native_runner_uses_shared_request_and_operation_limits() -> None:
    limits = load_runtime_limits()
    assert MAX_REQUEST_BYTES == limits["maxRequestBytes"] == 256 * 1024
    assert MAX_OPERATION_MS == limits["maxOperationMs"] == 120_000
    assert limits["maxHeaderBytes"] == 16 * 1024 * 1024
    assert limits["maxTotalHeaderBytes"] == 32 * 1024 * 1024
    assert limits["maxConfigJsonBytes"] == 1024 * 1024


def test_runner_checks_shared_header_limit_before_hashing_model_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = create_gpt2_model(tmp_path / "model")
    (model / "model.safetensors").write_bytes(struct.pack("<Q", 16 * 1024 * 1024 + 1))

    def should_not_hash(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("runner hashed a shard before validating its bounded header")

    monkeypatch.setattr(runner, "_sha256_file", should_not_hash)
    with pytest.raises(EngineError, match="header length"):
        handle_request({
            "protocolVersion": "1.0",
            "operation": "inspect-model",
            "modelPath": str(model),
        })


def test_inspection_returns_versioned_local_file_hashes(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")

    response = handle_request({
        "protocolVersion": "1.0",
        "requestId": "inspect-1",
        "operation": "inspect-model",
        "modelPath": str(model),
    })

    assert response["protocolVersion"] == "1.0"
    assert response["requestId"] == "inspect-1"
    assert response["ok"] is True
    assert response["result"]["architecture"] == "gpt2"
    weights = next(item for item in response["runtime"]["modelFiles"] if item["file"] == "model.safetensors")
    assert weights["sha256"] == hashlib.sha256((model / "model.safetensors").read_bytes()).hexdigest()
    config = next(item for item in response["runtime"]["modelFiles"] if item["file"] == "config.json")
    assert config["sha256"] == hashlib.sha256((model / "config.json").read_bytes()).hexdigest()
    assert response["runtime"]["manifestFingerprint"].startswith("manifest-sha256:")


@pytest.mark.parametrize("payload", [
    {"protocolVersion": "2.0", "operation": "inspect-model", "modelPath": "/tmp/model"},
    {"protocolVersion": "1.0", "operation": "inspect-model", "modelPath": "https://example.com/model"},
    {"protocolVersion": "1.0", "operation": "other", "modelPath": "/tmp/model"},
])
def test_rejects_unknown_protocol_remote_model_and_unknown_operation(payload: dict[str, object]) -> None:
    with pytest.raises(EngineError):
        handle_request(payload)


def test_json_lines_isolates_bad_request_and_processes_next_request(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")
    incoming = "{bad json}\n" + json.dumps({
        "protocolVersion": "1.0",
        "requestId": "after-error",
        "operation": "inspect-model",
        "modelPath": str(model),
    }) + "\n"
    outgoing = io.StringIO()

    assert serve_json_lines(io.StringIO(incoming), outgoing) == 0
    rows = [json.loads(line) for line in outgoing.getvalue().splitlines()]
    assert rows[0]["ok"] is False
    assert rows[0]["error"]["code"] == "INVALID_REQUEST"
    assert rows[1]["ok"] is True
    assert rows[1]["requestId"] == "after-error"


def test_json_lines_bounds_oversized_line_and_continues(tmp_path: Path) -> None:
    model = create_gpt2_model(tmp_path / "model")
    incoming = "x" * MAX_REQUEST_BYTES + "\n" + json.dumps({
        "protocolVersion": "1.0",
        "requestId": "after-overflow",
        "operation": "inspect-model",
        "modelPath": str(model),
    }) + "\n"
    outgoing = io.StringIO()

    assert serve_json_lines(io.StringIO(incoming), outgoing) == 0
    rows = [json.loads(line) for line in outgoing.getvalue().splitlines()]
    assert rows[0]["ok"] is False
    assert rows[0]["error"]["code"] == "INVALID_REQUEST"
    assert rows[1]["ok"] is True
    assert rows[1]["requestId"] == "after-overflow"


def test_json_lines_terminates_after_oversized_unterminated_request_without_draining() -> None:
    class OversizedStream:
        def __init__(self) -> None:
            self.reads = 0

        def readline(self, _size: int = -1) -> str:
            self.reads += 1
            if self.reads > 1:
                raise AssertionError("runner waited for an attacker-controlled newline")
            return "x" * (MAX_REQUEST_BYTES + 1)

    source = OversizedStream()
    output = io.StringIO()
    assert serve_json_lines(source, output) == 0
    assert source.reads == 1
    row = json.loads(output.getvalue())
    assert row["ok"] is False
    assert "256 KiB" in row["error"]["message"]


@pytest.mark.parametrize("requested_ms", [25, 30 * 60 * 1000])
def test_runner_clamps_experiment_timeout_to_shared_deadline(requested_ms: int, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    monkeypatch.setattr(runner, "_model_identity", lambda *_args, **_kwargs: {"files": [], "manifestFingerprint": "fixture", "manifest": {}})

    def fake_run(spec: dict[str, object], **_kwargs: object) -> dict[str, object]:
        captured.update(spec)
        return {"status": "completed", "runtime": {}}

    monkeypatch.setattr(runner, "run_experiment", fake_run)
    spec: dict[str, object] = {"resourceBudget": {"maxOperationMs": requested_ms}}
    response = handle_request({
        "protocolVersion": "1.0",
        "operation": "run-experiment",
        "modelPath": "/local/model",
        "spec": spec,
    })

    applied_ms = captured["resourceBudget"]["maxOperationMs"]
    assert response["ok"] is True
    assert 1 <= applied_ms <= min(requested_ms, MAX_OPERATION_MS)
    assert spec["resourceBudget"]["maxOperationMs"] == requested_ms


def test_native_runner_experiment_uses_local_files_without_socket_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model = tmp_path / "tiny-gpt2"
    create_tiny_gpt2_with_tokenizer(model)

    def no_socket(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("native model loading attempted network access")

    monkeypatch.setattr(socket.socket, "connect", no_socket)
    spec = basic_spec("tiny-local")
    spec["evaluation"] = {"metric": "target-token-probability", "examples": [{"inputText": "hello", "targetText": "world"}]}
    response = handle_request({
        "protocolVersion": "1.0",
        "requestId": "local-run",
        "operation": "run-experiment",
        "modelPath": str(model),
        "device": "cpu",
        "spec": spec,
    })

    assert response["ok"] is True
    assert response["result"]["status"] == "completed"
    assert response["runtime"]["requestedDevice"] == "cpu"
    assert response["runtime"]["actualDevices"] == ["cpu"]
    assert response["runtime"]["computeDtype"] == "float32"
    assert response["result"]["runtime"]["actualDevices"] == ["cpu"]
    assert response["runtime"]["modelFiles"]
