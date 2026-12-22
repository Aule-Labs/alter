from __future__ import annotations

from types import SimpleNamespace

import pytest
from alter_engine.errors import EngineError
from alter_engine.experiments import DEFAULT_BUDGET, _check_device_memory


def _mock_mps_torch(*, available: bool = True, recommended_bytes: int = 10_000, allocated_bytes: int = 1_000) -> SimpleNamespace:
    return SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)),
        mps=SimpleNamespace(
            recommended_max_memory=lambda: recommended_bytes,
            current_allocated_memory=lambda: allocated_bytes,
        ),
    )


def test_mps_checks_model_estimate_against_reported_process_capacity() -> None:
    budget = DEFAULT_BUDGET | {"maxGpuBytes": 9_000}
    _check_device_memory("mps", 8_500, budget, _mock_mps_torch())

    with pytest.raises(EngineError) as over_capacity:
        _check_device_memory("mps", 9_001, budget, _mock_mps_torch())
    assert over_capacity.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert over_capacity.value.details["availableGpuBytes"] == 9_000


def test_mps_unavailable_and_unsupported_mlx_fail_explicitly() -> None:
    with pytest.raises(EngineError) as unavailable:
        _check_device_memory("mps", 1, DEFAULT_BUDGET | {"maxGpuBytes": 1_000}, _mock_mps_torch(available=False))
    assert unavailable.value.code == "BACKEND_UNAVAILABLE"

    with pytest.raises(EngineError) as mlx:
        _check_device_memory("mlx", 1, DEFAULT_BUDGET | {"maxGpuBytes": 1_000}, SimpleNamespace())
    assert mlx.value.code == "BACKEND_UNAVAILABLE"
    assert "separate MLX model backend" in mlx.value.message


def test_cpu_path_does_not_require_accelerator_memory_api() -> None:
    _check_device_memory("cpu", 1, DEFAULT_BUDGET, SimpleNamespace())
