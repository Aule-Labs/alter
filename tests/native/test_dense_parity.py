from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.nn import functional

FIXTURE = Path(__file__).parents[1] / "parity" / "dense-v1.json"


def test_pytorch_reference_matches_shared_browser_dense_fixture() -> None:
    """Check the same deterministic model against the browser-side parity golden."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    reference = fixture["reference"]
    layers = fixture["layers"]
    tensors = fixture["tensors"]

    def tensor(name: str) -> torch.Tensor:
        descriptor = tensors[name]
        return torch.tensor(descriptor["values"], dtype=torch.float32).reshape(descriptor["shape"])

    inputs = torch.tensor(fixture["evaluation"]["input"], dtype=torch.float32)
    first = layers[0]
    hidden = functional.linear(inputs, tensor(first["weight"]), tensor(first["bias"]))
    if first["activation"] == "relu":
        hidden = functional.relu(hidden)
    baseline = functional.linear(hidden, tensor(layers[1]["weight"]), tensor(layers[1]["bias"]))
    scale = float(fixture["intervention"]["scale"])
    modified = functional.linear(hidden * scale, tensor(layers[1]["weight"]), tensor(layers[1]["bias"]))
    target = fixture["evaluation"]["target_index"]
    baseline_probability = torch.softmax(baseline, dim=-1)[target].item()
    modified_probability = torch.softmax(modified, dim=-1)[target].item()
    tolerance = reference["absolute_tolerance"]
    relative_tolerance = reference["relative_tolerance"]

    assert reference["backend"] == "pytorch-cpu"
    assert torch.allclose(
        hidden,
        torch.tensor(reference["selected_hidden_activation"], dtype=torch.float32),
        atol=tolerance,
        rtol=relative_tolerance,
    )
    assert torch.allclose(
        baseline,
        torch.tensor(reference["baseline_logits"], dtype=torch.float32),
        atol=tolerance,
        rtol=relative_tolerance,
    )
    assert torch.allclose(
        modified,
        torch.tensor(reference["modified_logits"], dtype=torch.float32),
        atol=tolerance,
        rtol=relative_tolerance,
    )
    assert math.isclose(baseline_probability, reference["baseline_target_probability"], abs_tol=tolerance, rel_tol=relative_tolerance)
    assert math.isclose(modified_probability, reference["modified_target_probability"], abs_tol=tolerance, rel_tol=relative_tolerance)
    assert math.isclose(modified_probability - baseline_probability, reference["probability_delta"], abs_tol=tolerance, rel_tol=relative_tolerance)
