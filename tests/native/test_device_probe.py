from __future__ import annotations

import time
from types import SimpleNamespace

from alter_engine import device


def test_probe_records_sources_for_ram_cuda_and_mps(monkeypatch) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (5_000, 10_000),
            get_device_properties=lambda index: SimpleNamespace(name="test CUDA", major=9, minor=0),
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(recommended_max_memory=lambda: 20_000, current_allocated_memory=lambda: 2_000),
    )
    fake_psutil = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(total=64_000, available=32_000))

    def fake_import(name: str):
        if name == "torch":
            return fake_torch
        if name == "psutil":
            return fake_psutil
        raise ImportError(name)

    monkeypatch.setattr(device.importlib, "import_module", fake_import)
    result = device.probe_native_device(timeout_ms=500)
    payload = result.as_dict()

    assert payload["schemaVersion"] == "1.0"
    assert payload["backends"]["cpu"]["available"] == {"value": True, "source": "measured"}
    assert payload["backends"]["cpu"]["ramTotalBytes"] == {"value": 64_000, "source": "reported"}
    assert payload["backends"]["cpu"]["ramAvailableBytes"] == {"value": 32_000, "source": "measured"}
    assert payload["backends"]["cuda"]["freeBytes"] == {"value": 5_000, "source": "measured"}
    assert payload["backends"]["cuda"]["totalBytes"] == {"value": 10_000, "source": "reported"}
    assert payload["backends"]["cuda"]["computeCapability"] == {"value": "9.0", "source": "reported"}
    assert payload["backends"]["mps"]["recommendedMaxBytes"] == {"value": 20_000, "source": "reported"}
    assert payload["backends"]["mps"]["allocatedBytes"] == {"value": 2_000, "source": "measured"}
    assert result.timed_out is False


def test_probe_preserves_unknown_when_optional_dependencies_or_fields_are_missing(monkeypatch) -> None:
    def missing_import(name: str):
        raise ImportError(name)

    monkeypatch.setattr(device.importlib, "import_module", missing_import)
    payload = device.probe_native_device(timeout_ms=500).as_dict()

    assert payload["backends"]["cpu"]["available"]["value"] is True
    assert payload["backends"]["cpu"]["ramTotalBytes"]["source"] == "unknown"
    assert payload["backends"]["cuda"]["available"]["source"] == "unknown"
    assert payload["backends"]["mps"]["recommendedMaxBytes"]["source"] == "unknown"


def test_probe_returns_unknown_at_deadline(monkeypatch) -> None:
    def slow_probe():
        time.sleep(0.15)
        return device._empty_probe(150, "done", timed_out=False)

    monkeypatch.setattr(device, "_probe_once", slow_probe)
    started = time.monotonic()
    report = device.probe_native_device(timeout_ms=20)
    elapsed = time.monotonic() - started

    assert report.timed_out is True
    assert report.elapsed_ms.source == "measured"
    assert report.cuda_available.source == "unknown"
    assert elapsed < 0.12


def test_invalid_probe_timeout_does_not_guess_values() -> None:
    payload = device.probe_native_device(timeout_ms=0).as_dict()
    assert payload["timedOut"] is False
    assert payload["backends"]["cuda"]["available"]["source"] == "unknown"
