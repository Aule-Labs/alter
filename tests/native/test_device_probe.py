from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from alter_engine import device


def test_probe_records_cpu_ram_and_leaves_gpu_fields_unknown_without_importing_torch(monkeypatch) -> None:
    fake_psutil = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=64_000, available=32_000))
    imported = []

    def fake_import(name: str):
        imported.append(name)
        if name == "psutil":
            return fake_psutil
        if name == "torch":
            raise AssertionError("GPU runtime must not be imported by the native device probe.")
        raise ImportError(name)

    monkeypatch.setattr(device.importlib, "import_module", fake_import)
    result = device._probe_once()
    payload = result.as_dict()

    assert payload["schemaVersion"] == "1.0"
    assert payload["backends"]["cpu"]["available"] == {"value": True, "source": "measured"}
    assert payload["backends"]["cpu"]["ramTotalBytes"] == {"value": 64_000, "source": "reported"}
    assert payload["backends"]["cpu"]["ramAvailableBytes"] == {"value": 32_000, "source": "measured"}
    assert payload["backends"]["cuda"]["available"]["source"] == "unknown"
    assert payload["backends"]["cuda"]["freeBytes"] == {
        "value": None,
        "source": "unknown",
        "detail": "Device-wide free GPU memory is unknown because no CUDA memory query was made.",
    }
    assert payload["backends"]["cuda"]["totalBytes"]["source"] == "unknown"
    assert payload["backends"]["mps"]["recommendedMaxBytes"]["source"] == "unknown"
    assert payload["backends"]["mps"]["allocatedBytes"]["source"] == "unknown"
    assert imported == ["psutil"]
    assert "Device-wide free GPU memory is unknown." in payload["notes"]
    assert result.timed_out is False


def test_probe_preserves_unknown_when_optional_dependencies_or_fields_are_missing(monkeypatch) -> None:
    def missing_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr(device.importlib, "import_module", missing_import)
    payload = device._probe_once().as_dict()

    assert payload["backends"]["cpu"]["available"]["value"] is True
    assert payload["backends"]["cpu"]["ramTotalBytes"]["source"] == "unknown"
    assert payload["backends"]["cuda"]["available"]["source"] == "unknown"
    assert payload["backends"]["mps"]["recommendedMaxBytes"]["source"] == "unknown"


def test_probe_decodes_completed_child_result(monkeypatch) -> None:
    fixture = replace(
        device._empty_probe(0.0, "fixture", timed_out=False),
        platform_name=device.SourcedValue("TestOS", "reported"),
        cpu_available=device.SourcedValue(True, "measured"),
    )
    encoded = json.dumps({"result": asdict(fixture)})
    monkeypatch.setattr(device, "_PROBE_WORKER_SCRIPT", f"print({encoded!r})")

    report = device.probe_native_device(timeout_ms=2_000)

    assert report.timed_out is False
    assert report.platform_name.value == "TestOS"
    assert report.cpu_available == device.SourcedValue(True, "measured")
    assert report.elapsed_ms.source == "measured"


def test_probe_kills_blocking_child_before_return(monkeypatch, tmp_path) -> None:
    pid_path = tmp_path / "probe-worker.pid"
    monkeypatch.setattr(
        device,
        "_PROBE_WORKER_SCRIPT",
        f'import os, signal, time; from pathlib import Path; Path({str(pid_path)!r}).write_text(str(os.getpid())); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(5)',
    )
    timeout_ms = 250
    cleanup_margin_ms = 350
    started = time.monotonic()
    report = device.probe_native_device(timeout_ms=timeout_ms)
    elapsed = time.monotonic() - started

    assert report.timed_out is True
    assert report.elapsed_ms.source == "measured"
    assert report.cuda_available.source == "unknown"
    assert "worker exited within cleanup" in (report.cuda_available.detail or "")
    assert elapsed <= timeout_ms / 1000 + cleanup_margin_ms / 1000
    assert pid_path.exists()
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_path.read_text()), 0)


def test_invalid_probe_timeout_does_not_guess_values() -> None:
    payload = device.probe_native_device(timeout_ms=0).as_dict()
    assert payload["timedOut"] is False
    assert payload["backends"]["cuda"]["available"]["source"] == "unknown"
