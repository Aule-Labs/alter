from __future__ import annotations

import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from alter_engine.cli import main


def _write_safetensors(path: Path, tensors: list[tuple[str, list[float]]]) -> None:
    payload = bytearray()
    header: dict[str, Any] = {}
    for name, values in tensors:
        start = len(payload)
        payload.extend(struct.pack("<" + "f" * len(values), *values))
        header[name] = {
            "dtype": "F32",
            "shape": [len(values)],
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def test_weight_commands_help_exposes_bounds_filters_and_report_actions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for command in ("diff", "radar"):
        with pytest.raises(SystemExit) as help_exit:
            main([command, "--help"])
        output = capsys.readouterr().out
        assert help_exit.value.code == 0
        assert "--tensor-pattern" in output
        assert "--tensor-regex" in output
        assert "--max-remote-bytes" in output
        assert "--max-working-memory-bytes" in output
        assert "--html" in output
        exit_codes = output.split("Exit codes:", maxsplit=1)[1].lower()
        assert "0" in exit_codes and (
            "success" in exit_codes or "completed" in exit_codes
        )
        assert "2" in exit_codes and "invalid" in exit_codes
        assert "mismatch" in exit_codes or "request-level" in exit_codes
        assert "3" in exit_codes and "limit" in exit_codes and "time" in exit_codes
        assert "4" in exit_codes and "fetch" in exit_codes
        assert "network" in exit_codes or "remote" in exit_codes


def test_terminal_report_prints_one_component_rollup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tensor = "transformer.h.0.mlp.c_fc.weight"
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_safetensors(base, [(tensor, [1, 2])])
    _write_safetensors(target, [(tensor, [2, 4])])

    assert main(["diff", str(base), str(target)]) == 0
    output = capsys.readouterr().out

    assert output.count("Component roll-up") == 1
    assert "mlp_up" in output
    assert "relativeL2Delta=" in output


def test_diff_and_radar_json_output_and_html_are_self_contained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "transformer.h.0.mlp.c_fc.weight"
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    model_a = tmp_path / "model-a.safetensors"
    model_b = tmp_path / "model-b.safetensors"
    _write_safetensors(base, [(name, [0, 0])])
    _write_safetensors(target, [(name, [1, -1])])
    _write_safetensors(model_a, [(name, [1, 0])])
    _write_safetensors(model_b, [(name, [0, 1])])

    assert main(["diff", str(base), str(target), "--json"]) == 0
    diff = json.loads(capsys.readouterr().out)
    assert diff["operation"] == "weight-diff"
    assert diff["summary"]["matchedTensorCount"] == 1
    assert diff["tensors"][0]["metrics"]["deltaL2"] == pytest.approx(2**0.5)

    assert main(["radar", str(base), str(model_a), str(model_b), "--json"]) == 0
    radar = json.loads(capsys.readouterr().out)
    assert radar["operation"] == "conflict-radar"
    assert radar["summary"]["matchedTensorCount"] == 1

    html_path = tmp_path / "weight-report.html"
    assert main(["diff", str(base), str(target), "--html", str(html_path)]) == 0
    capsys.readouterr()
    html = html_path.read_text(encoding="utf-8")
    assert "Weight Diff" in html
    assert "transformer.h.0.mlp.c_fc.weight" in html
    assert "<script src=" not in html.lower()
    assert "<link href=" not in html.lower()
    assert "@import" not in html.lower()
    assert "url(http://" not in html.lower()
    assert "url(https://" not in html.lower()
    assert "fetch(" not in html.lower()
    assert html.count('xmlns="http://www.w3.org/2000/svg"') == 1


def test_cli_parser_and_report_failures_have_stable_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_safetensors(base, [("weight", [1])])
    _write_safetensors(target, [("weight", [2])])

    with pytest.raises(SystemExit) as invalid_limit:
        main(["diff", str(base), str(target), "--max-remote-bytes", "0"])
    assert invalid_limit.value.code == 2
    capsys.readouterr()

    assert (
        main(["diff", str(tmp_path / "missing.safetensors"), str(target), "--json"])
        == 2
    )
    error = json.loads(capsys.readouterr().err)
    assert error["error"]["code"] == "MODEL_INVALID"

    mismatch = tmp_path / "shape-mismatch.safetensors"
    _write_safetensors(mismatch, [("weight", [1, 2, 3])])
    assert main(["diff", str(base), str(mismatch), "--json"]) == 0
    mismatch_report = json.loads(capsys.readouterr().out)
    assert mismatch_report["tensors"][0]["status"] == "shapeMismatch"
    assert "metrics" not in mismatch_report["tensors"][0]


def test_cli_reports_regex_timeout_as_resource_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    adversarial_name = "a" * 256 + "!"
    base = tmp_path / "base.safetensors"
    target = tmp_path / "target.safetensors"
    _write_safetensors(base, [(adversarial_name, [1])])
    _write_safetensors(target, [(adversarial_name, [2])])

    assert (
        main(
            [
                "diff",
                str(base),
                str(target),
                "--tensor-regex",
                "(a|aa)+$",
                "--json",
            ]
        )
        == 3
    )
    error = json.loads(capsys.readouterr().err)
    assert error["error"]["code"] == "OPERATION_TIMEOUT"


def test_cli_layer_filter_fetches_only_selected_remote_payload_ranges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    selected = "transformer.h.1.mlp.c_fc.weight"
    excluded = "transformer.h.0.mlp.c_fc.weight"
    remote_file = tmp_path / "remote.safetensors"
    _write_safetensors(remote_file, [(excluded, [11]), (selected, [21])])
    body = remote_file.read_bytes()
    header_length = struct.unpack("<Q", body[:8])[0]
    header = json.loads(body[8 : 8 + header_length])
    data_start = 8 + header_length
    selected_offsets = header[selected]["data_offsets"]
    excluded_offsets = header[excluded]["data_offsets"]
    payload_ranges: list[tuple[int, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/config.json":
                payload = json.dumps(
                    {"model_type": "gpt2", "n_layer": 2, "n_head": 2, "n_embd": 4}
                ).encode()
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
        local_base = tmp_path / "base-local.safetensors"
        _write_safetensors(local_base, [(excluded, [11]), (selected, [20])])
        url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        assert main(["diff", str(local_base), url, "--layers", "1", "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    selected_range = (
        data_start + selected_offsets[0],
        data_start + selected_offsets[1],
    )
    excluded_range = (
        data_start + excluded_offsets[0],
        data_start + excluded_offsets[1],
    )
    assert selected_range in payload_ranges
    assert excluded_range not in payload_ranges
    assert [row["name"] for row in report["tensors"]] == [selected]


def test_cli_remote_fetch_failure_returns_network_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    local = tmp_path / "local.safetensors"
    _write_safetensors(local, [("weight", [1])])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_error(503, "synthetic network failure")

        def log_message(self, *_args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.safetensors"
        exit_code = main(["diff", str(local), url, "--json"])
        error = json.loads(capsys.readouterr().err)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert exit_code == 4
    assert error["error"]["code"] == "REMOTE_FETCH_FAILED"
