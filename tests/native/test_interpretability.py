from __future__ import annotations

from types import SimpleNamespace

import pytest

from alter_engine.errors import EngineError
from alter_engine.interpretability import ActivationCaptureSession, ActivationPatchSession


torch = pytest.importorskip("torch")


class _FakeAttention(torch.nn.Module):
    def forward(self, value: object) -> tuple[object, None]:
        return value + 10, None  # type: ignore[operator]


class _FakeMlp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c_fc = torch.nn.Identity()

    def forward(self, value: object) -> object:
        intermediate = self.c_fc(value)
        return intermediate * 2  # type: ignore[operator]


class _FakeBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _FakeAttention()
        self.mlp = _FakeMlp()

    def forward(self, value: object) -> tuple[object, None]:
        attention = self.attn(value)[0]
        return self.mlp(attention), None


class _FakeGpt2(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = torch.nn.Module()
        self.transformer.h = torch.nn.ModuleList([_FakeBlock()])
        self.config = SimpleNamespace(n_embd=3, n_inner=3)

    def forward(self, value: object) -> object:
        return self.transformer.h[0](value)[0]


def test_capture_supports_explicit_locations_and_token_selection() -> None:
    model = _FakeGpt2()
    source = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    specs = [
        {"layer": 0, "location": "resid_pre", "tokenPositions": [1]},
        {"layer": 0, "location": "resid_post", "tokenPositions": [0]},
        {"layer": 0, "location": "attn_out", "tokenPositions": [1]},
        {"layer": 0, "location": "mlp_out", "tokenPositions": [0, 1]},
        {"layer": 0, "location": "mlp_intermediate", "tokenPositions": [0]},
    ]

    with ActivationCaptureSession(model, specs, torch, max_elements=100, max_sequence_tokens=2) as session:
        result = model(source)

    assert result.shape == (1, 2, 3)
    assert [capture[0].shape for capture in session.values] == [(1, 1, 3), (1, 1, 3), (1, 1, 3), (1, 2, 3), (1, 1, 3)]
    assert torch.equal(session.values[0][0], source[:, 1:2, :])
    assert torch.equal(session.values[2][0], source[:, 1:2, :] + 10)
    assert torch.equal(session.values[3][0], (source[:, 0:2, :] + 10) * 2)
    assert not model.transformer.h[0]._forward_hooks


def test_capture_budget_is_checked_before_hooks_are_installed() -> None:
    model = _FakeGpt2()

    with pytest.raises(EngineError) as error:
        ActivationCaptureSession(model, [{"layer": 0, "location": "mlp_intermediate"}], torch, max_elements=2, max_sequence_tokens=2)

    assert error.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert not model.transformer.h[0]._forward_hooks


def test_capture_checks_runtime_batch_and_total_captured_elements() -> None:
    model = _FakeGpt2()
    session = ActivationCaptureSession(
        model,
        [{"layer": 0, "location": "mlp_out", "tokenPositions": [0]}],
        torch,
        max_elements=3,
        max_sequence_tokens=2,
    )
    with session:
        model(torch.zeros((1, 2, 3)))
        with pytest.raises(EngineError) as over_budget:
            model(torch.zeros((1, 2, 3)))

    assert over_budget.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert len(session.values[0]) == 1
    assert not model.transformer.h[0].mlp._forward_hooks


def test_capture_checks_actual_batch_size_and_sequence_limit() -> None:
    model = _FakeGpt2()
    with ActivationCaptureSession(
        model,
        [{"layer": 0, "location": "mlp_out", "tokenPositions": [0]}],
        torch,
        max_elements=3,
        max_sequence_tokens=2,
    ) as session:
        with pytest.raises(EngineError) as batch_budget:
            model(torch.zeros((2, 2, 3)))
    assert batch_budget.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert session.values == [[]]

    with ActivationCaptureSession(
        model,
        [{"layer": 0, "location": "mlp_out", "tokenPositions": [0]}],
        torch,
        max_elements=100,
        max_sequence_tokens=2,
    ) as session:
        with pytest.raises(EngineError) as sequence_limit:
            model(torch.zeros((1, 3, 3)))
    assert sequence_limit.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert session.values == [[]]


def test_capture_install_is_idempotent_and_pre_resolves_all_modules() -> None:
    model = _FakeGpt2()
    session = ActivationCaptureSession(model, [{"layer": 0, "location": "resid_pre"}], torch)
    session.install()
    session.install()
    assert len(model.transformer.h[0]._forward_pre_hooks) == 1
    session.close()

    del model.transformer.h[0].mlp
    with pytest.raises(EngineError):
        ActivationCaptureSession(
            model,
            [
                {"layer": 0, "location": "resid_pre"},
                {"layer": 0, "location": "mlp_out"},
            ],
            torch,
        ).install()
    assert not model.transformer.h[0]._forward_pre_hooks


def test_capture_rejects_unsupported_location_and_out_of_range_position() -> None:
    model = _FakeGpt2()

    with pytest.raises(EngineError) as unsupported:
        ActivationCaptureSession(model, [{"layer": 0, "location": "qkv"}], torch)
    assert unsupported.value.code == "OPERATION_UNSUPPORTED"

    with ActivationCaptureSession(model, [{"layer": 0, "location": "mlp_out", "tokenPositions": [2]}], torch) as session:
        with pytest.raises(EngineError) as out_of_range:
            model(torch.zeros((1, 2, 3)))
    assert out_of_range.value.code == "INVALID_REQUEST"
    assert session.values == [[]]


def test_patch_replaces_only_explicit_destination_positions_and_cleans_up() -> None:
    model = _FakeGpt2()
    reference_input = torch.ones((1, 2, 3))
    comparison_input = torch.zeros((1, 2, 3))

    with ActivationCaptureSession(model, [{"layer": 0, "location": "resid_pre"}], torch) as capture:
        model(reference_input)
    reference_activation = capture.values[0][0]
    original = model(comparison_input).detach().clone()

    with ActivationPatchSession(
        model,
        {
            "layer": 0,
            "location": "resid_pre",
            "sourcePositions": [0],
            "destinationPositions": [1],
        },
        reference_activation,
        torch,
    ):
        patched = model(comparison_input).detach().clone()

    expected = original.clone()
    expected[:, 1, :] = (reference_input[:, 0, :] + 10) * 2
    assert torch.equal(patched[:, 0, :], original[:, 0, :])
    assert torch.equal(patched[:, 1, :], expected[:, 1, :])
    assert torch.equal(model(comparison_input), original)
    assert not model.transformer.h[0]._forward_pre_hooks


def test_patch_rejects_mismatched_positions_and_dimensions() -> None:
    model = _FakeGpt2()
    reference = torch.zeros((1, 2, 3))
    with pytest.raises(EngineError) as mismatch:
        ActivationPatchSession(
            model,
            {"layer": 0, "location": "mlp_out", "sourcePositions": [0], "destinationPositions": [0, 1]},
            reference,
            torch,
        )
    assert mismatch.value.code == "INVALID_REQUEST"

    with pytest.raises(EngineError) as source_range:
        ActivationPatchSession(
            model,
            {"layer": 0, "location": "mlp_out", "sourcePositions": [2], "destinationPositions": [0]},
            reference,
            torch,
        )
    assert source_range.value.code == "INVALID_REQUEST"


def test_patch_checks_reference_budget_before_copying_selected_positions() -> None:
    model = _FakeGpt2()
    reference = torch.zeros((1, 100, 3))
    with pytest.raises(EngineError) as over_budget:
        ActivationPatchSession(
            model,
            {"layer": 0, "location": "mlp_out", "sourcePositions": [50], "destinationPositions": [0]},
            reference,
            torch,
            max_elements=2,
        )
    assert over_budget.value.code == "MEMORY_BUDGET_EXCEEDED"

    session = ActivationPatchSession(
        model,
        {"layer": 0, "location": "mlp_out", "sourcePositions": [50], "destinationPositions": [0]},
        reference,
        torch,
        max_elements=3,
    )
    assert session.reference.shape == (1, 1, 3)


def test_patch_hook_is_removed_when_forward_raises() -> None:
    model = _FakeGpt2()
    reference = torch.zeros((1, 2, 3))
    session = ActivationPatchSession(
        model,
        {"layer": 0, "location": "resid_post", "sourcePositions": [0], "destinationPositions": [0]},
        reference,
        torch,
    )
    session.install()
    session.close()
    session.close()
    assert not model.transformer.h[0]._forward_hooks
