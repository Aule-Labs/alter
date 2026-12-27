from __future__ import annotations

from pathlib import Path

import pytest
from alter_engine.errors import EngineError
from alter_engine.experiments import (
    DEFAULT_BUDGET,
    _check_device_memory,
    run_activation_patch,
    run_dataset_experiment,
    run_experiment,
    scan_components,
)
from test_experiments import basic_spec, create_tiny_gpt2_with_tokenizer


def test_cpu_memory_gate_does_not_require_accelerator_apis() -> None:
    _check_device_memory("cpu", 1, DEFAULT_BUDGET, object())


@pytest.mark.parametrize("device_name", ["cuda", "cuda:0", "mps", "mlx"])
def test_device_memory_gate_rejects_accelerators_without_probing_them(device_name: str) -> None:
    with pytest.raises(EngineError) as error:
        _check_device_memory(device_name, 1, DEFAULT_BUDGET, object())

    assert error.value.code == "BACKEND_UNAVAILABLE"
    assert "CPU-only" in error.value.message


@pytest.mark.parametrize("device_name", ["cuda", "mps"])
def test_native_entrypoints_reject_gpu_devices_before_model_io(device_name: str) -> None:
    with pytest.raises(EngineError) as experiment_error:
        run_experiment(basic_spec(), model_path="not-loaded", device_name=device_name)
    assert experiment_error.value.code == "BACKEND_UNAVAILABLE"

    with pytest.raises(EngineError) as patch_error:
        run_activation_patch({}, model_path="not-loaded", device_name=device_name)
    assert patch_error.value.code == "BACKEND_UNAVAILABLE"

    with pytest.raises(EngineError) as scan_error:
        scan_components({}, model_path="not-loaded", device_name=device_name)
    assert scan_error.value.code == "BACKEND_UNAVAILABLE"

    with pytest.raises(EngineError) as dataset_error:
        run_dataset_experiment({}, model_path="not-loaded", device_name=device_name)
    assert dataset_error.value.code == "BACKEND_UNAVAILABLE"


def test_tiny_local_gpt2_executes_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model_path = tmp_path / "tiny-gpt2-cpu"
    create_tiny_gpt2_with_tokenizer(model_path)
    spec = basic_spec("tiny-gpt2-cpu")
    spec["evaluation"]["examples"] = [{"inputText": "hello", "targetText": "world"}]

    result = run_experiment(spec, model_path=str(model_path), device_name="cpu", include_runtime_metadata=True)

    assert result["status"] == "completed"
    assert result["runtime"]["actualDevices"] == ["cpu"]
    assert result["runtime"]["computeDtype"] == "float32"
