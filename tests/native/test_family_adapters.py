from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from alter_engine.errors import EngineError
from alter_engine.family_adapters import (
    CANONICAL_HOOK_NAMES,
    GPT2_ADAPTER,
    GPT_NEOX_ADAPTER,
    LLAMA_ADAPTER,
    MAX_VERIFY_CAPTURE_BYTES,
    MISTRAL_ADAPTER,
    QWEN2_ADAPTER,
    HookBinding,
    _capture_canonical,
    _preflight_capture_bytes,
    adapter_status_report,
    detect_adapter,
)
from test_safetensors import f32, write_safetensors

PARAMETER_INITIALIZATION_V1 = {
    "id": "integer-formula-v1",
    "phaseFormula": "(i*97 + i*i*17 + parameterIndex*193 + seed*271) % 8191",
    "valueFormula": "(phase - 4095) / 131072",
    "normWeightAdjustment": "add 1.0 when name ends in weight and contains norm, .ln_, or layernorm (case-insensitive)",
}


def test_gpt2_adapter_detects_typed_and_serialized_model_specs() -> None:
    spec = {"familyId": "gpt2", "modelType": "gpt2"}
    assert GPT2_ADAPTER.detect(spec) is True
    assert detect_adapter(spec) is GPT2_ADAPTER
    assert GPT2_ADAPTER.detect({"familyId": "llama", "modelType": "llama"}) is False
    assert detect_adapter({"familyId": "llama", "modelType": "llama"}) is LLAMA_ADAPTER


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ({"familyId": "llama", "modelType": "llama"}, LLAMA_ADAPTER),
        ({"familyId": "mistral", "modelType": "mistral"}, MISTRAL_ADAPTER),
        ({"familyId": "qwen2", "modelType": "qwen2"}, QWEN2_ADAPTER),
        ({"familyId": "gpt_neox", "modelType": "gpt_neox"}, GPT_NEOX_ADAPTER),
        ({"familyId": "pythia", "modelType": "gpt_neox"}, GPT_NEOX_ADAPTER),
    ],
)
def test_supported_family_specs_resolve_to_one_explicit_adapter(spec: dict[str, str], expected: object) -> None:
    assert detect_adapter(spec) is expected


def test_gpt2_adapter_declares_every_canonical_hook_once() -> None:
    from alter_engine.model_spec import CANONICAL_HOOK_NAMES as MODEL_SPEC_HOOK_NAMES

    names = tuple(binding.name for binding in GPT2_ADAPTER.hook_bindings)
    assert CANONICAL_HOOK_NAMES == MODEL_SPEC_HOOK_NAMES
    assert names == CANONICAL_HOOK_NAMES
    assert tuple(GPT2_ADAPTER.hooks) == CANONICAL_HOOK_NAMES
    assert len(set(names)) == len(names)


def test_adapter_registry_separates_fixture_parity_from_pretrained_and_intervention_support() -> None:
    rows = {row["familyId"]: row for row in adapter_status_report()}
    assert set(rows) == {"gpt2", "llama", "mistral", "qwen2", "gpt_neox"}
    assert all(row["evidenceLevel"] == "deterministic-transformers-fixture" for row in rows.values())
    assert all(row["pretrainedCheckpointParityVerified"] is False for row in rows.values())
    assert rows["gpt2"]["interventionsVerified"] is True
    assert rows["llama"]["interventionsVerified"] is True
    assert all(rows[family]["interventionsVerified"] is False for family in rows if family not in {"gpt2", "llama"})


def _hook_sample(name: str, value: object) -> list[float]:
    if name.startswith("attn_pattern:"):
        sample = value[0, 0, 0, :]
    elif value.ndim >= 3:
        sample = value[0, 0, :]
    else:
        sample = value.reshape(-1)[:8]
    return [float(item) for item in sample.tolist()]


def _initialize_reference_parameters_deterministically(model: object, seed: int, torch: object) -> None:
    """Assign synthetic reference weights independently of platform RNG kernels."""
    norm_markers = ("norm", ".ln_", "layernorm")
    with torch.no_grad():
        for parameter_index, (name, parameter) in enumerate(model.named_parameters()):
            count = parameter.numel()
            values = [
                (((index * 97 + index * index * 17 + parameter_index * 193 + seed * 271) % 8191) - 4095)
                / 131072.0
                for index in range(count)
            ]
            if name.endswith("weight") and any(marker in name.casefold() for marker in norm_markers):
                values = [value + 1.0 for value in values]
            deterministic = torch.tensor(values, dtype=parameter.dtype, device=parameter.device).reshape(parameter.shape)
            parameter.copy_(deterministic)


@pytest.mark.parametrize("fixture_id", [
    "gpt2",
    "llama-bias-off",
    "llama-bias-on",
    "mistral",
    "qwen2-theta-10000",
    "qwen2-theta-50000",
    "gpt_neox",
])
def test_family_loader_matches_stored_transformers_reference_fixture(
    tmp_path: Path,
    fixture_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import alter_engine.family_adapters as adapters

    # The fixture verifies adapter parity, not the host memory probe. Supply a
    # known measurement so the test is portable to hosts that cannot report RAM.
    monkeypatch.setattr(adapters, "_available_host_bytes", lambda: 64 * 1024**3)
    fixture_path = Path(__file__).parent / "fixtures" / "family-adapter-reference.v1.json"
    manifest = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert sys.version_info[:2] >= (3, 12)
    assert manifest["pythonVersion"] == "3.12"
    assert manifest["referenceSource"].startswith("Hugging Face Transformers AutoModelForCausalLM")
    assert manifest["parameterInitialization"] == PARAMETER_INITIALIZATION_V1
    assert torch.__version__.partition("+")[0] == manifest["torchVersion"]
    assert torch.version.cuda is None
    assert manifest["torchVersionPolicy"] == "CPU-only 2.16.0 release; local wheel build suffix may be absent"
    assert transformers.__version__ == manifest["transformersVersion"]
    assert importlib.metadata.version("safetensors") == manifest["safetensorsVersion"]
    assert importlib.metadata.version("tokenizers") == manifest["tokenizersVersion"]
    assert manifest["schemaVersion"] == "1.0"
    fixture = next(item for item in manifest["fixtures"] if item["fixtureId"] == fixture_id)
    adapter_by_family = {
        "gpt2": GPT2_ADAPTER,
        "llama": LLAMA_ADAPTER,
        "mistral": MISTRAL_ADAPTER,
        "qwen2": QWEN2_ADAPTER,
        "gpt_neox": GPT_NEOX_ADAPTER,
    }
    config_by_family = {
        "gpt2": "GPT2Config",
        "llama": "LlamaConfig",
        "mistral": "MistralConfig",
        "qwen2": "Qwen2Config",
        "gpt_neox": "GPTNeoXConfig",
    }
    adapter = adapter_by_family[fixture["familyId"]]
    config = getattr(transformers, config_by_family[fixture["familyId"]])(**fixture["config"])
    config._attn_implementation = "eager"
    reference = transformers.AutoModelForCausalLM.from_config(config).eval()
    _initialize_reference_parameters_deterministically(reference, fixture["seed"], torch)
    model_path = tmp_path / fixture_id
    model_path.mkdir()
    reference.save_pretrained(model_path, safe_serialization=True)

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        digest.update(path.read_bytes())
        return digest.hexdigest()

    assert sha256(model_path / "config.json") == fixture["configSha256"]
    assert sha256(model_path / "model.safetensors") == fixture["weightSha256"]
    identity = "\0".join((fixture["fixtureId"], fixture["modelType"], fixture["configSha256"], fixture["weightSha256"]))
    assert hashlib.sha256(identity.encode()).hexdigest() == fixture["fixtureRevisionSha256"]
    input_ids = torch.tensor([fixture["promptTokenIds"]], dtype=torch.long)
    reference_logits, reference_hooks = _capture_canonical(reference, input_ids, adapter.hook_bindings, torch)
    assert reference_logits[0, -1, :].tolist() == pytest.approx(fixture["expectedFinalPositionLogits"], abs=manifest["absoluteTolerance"])
    assert set(reference_hooks) == set(fixture["expectedHookSamples"])
    for name, expected in fixture["expectedHookSamples"].items():
        assert _hook_sample(name, reference_hooks[name]) == pytest.approx(expected, abs=manifest["absoluteTolerance"])

    candidate = adapter.load(model_path, device="cpu")
    result = adapter.verify(
        reference,
        candidate,
        input_ids,
        top_k=manifest["topK"],
        absolute_tolerance=manifest["absoluteTolerance"],
    )
    assert result.passed is True
    assert result.family_id == adapter.family_id
    assert result.model_type == config.model_type
    assert result.max_abs_logit_difference <= manifest["absoluteTolerance"]
    assert result.top_k_agreement == 1.0
    assert tuple(binding.name for binding in adapter.hook_bindings) == CANONICAL_HOOK_NAMES
    assert set(result.hook_max_abs_differences) == set(reference_hooks)
    assert all(error <= manifest["absoluteTolerance"] for error in result.hook_max_abs_differences.values())
    if fixture["familyId"] in {"llama", "mistral", "qwen2"}:
        attention = reference.model.layers[0].self_attn
        if isinstance(fixture["qkvBias"], bool):
            assert (attention.q_proj.bias is not None) is fixture["qkvBias"]
            assert (attention.k_proj.bias is not None) is fixture["qkvBias"]
            assert (attention.v_proj.bias is not None) is fixture["qkvBias"]
    if fixture["familyId"] == "qwen2":
        assert config.num_key_value_heads == 1
        assert config.rope_theta in {10_000, 50_000}
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in reference.modules())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in candidate.modules())


def test_family_loader_enforces_local_model_size_limit(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    model_path = tmp_path / "tiny-gpt2"
    model_path.mkdir()
    GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=16, n_ctx=16, n_embd=8, n_layer=1, n_head=2)).save_pretrained(
        model_path,
        safe_serialization=True,
    )
    with pytest.raises(EngineError) as over_limit:
        GPT2_ADAPTER.load_local(model_path, max_model_bytes=1)
    assert over_limit.value.code == "MODEL_TOO_LARGE"


@pytest.mark.parametrize("device_name", ["cuda", "cuda:0", "mps", "mlx"])
def test_family_loader_rejects_accelerators_before_model_path_or_runtime_probe(device_name: str) -> None:
    with pytest.raises(EngineError) as error:
        GPT2_ADAPTER.load_local("not-loaded", device=device_name)

    assert error.value.code == "BACKEND_UNAVAILABLE"
    assert "CPU-only" in error.value.message


@pytest.mark.parametrize("device_name", ["cuda", "mps"])
def test_adapter_memory_preflight_rejects_gpu_without_measuring_any_memory(
    device_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import alter_engine.family_adapters as adapters

    monkeypatch.setattr(adapters, "_available_host_bytes", lambda: pytest.fail("GPU request must be rejected before memory probes."))
    with pytest.raises(EngineError) as error:
        adapters._check_adapter_memory(1, device_name, object())

    assert error.value.code == "BACKEND_UNAVAILABLE"
    assert "CPU-only" in error.value.message


def test_family_loader_rejects_oversized_config_before_transformers_allocates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import alter_engine.family_adapters as adapters

    monkeypatch.setattr(adapters, "_available_host_bytes", lambda: 64 * 1024**3)
    model = tmp_path / "large-config"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "num_hidden_layers": 200,
        "hidden_size": 100_000,
        "num_attention_heads": 100,
        "num_key_value_heads": 100,
        "intermediate_size": 100_000,
        "vocab_size": 100_000,
        "max_position_embeddings": 4096,
    }), encoding="utf-8")
    write_safetensors(model / "model.safetensors", [("model.embed_tokens.weight", "F32", [1], f32(0.0))])

    with pytest.raises(EngineError, match="host-memory budget"):
        LLAMA_ADAPTER.load_local(model)


def test_adapter_memory_preflight_fails_closed_when_host_ram_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import alter_engine.family_adapters as adapters

    monkeypatch.setitem(sys.modules, "psutil", None)

    def unavailable_sysconf(_name: str) -> int:
        raise OSError("sysconf is unavailable")

    monkeypatch.setattr(adapters.os, "sysconf", unavailable_sysconf, raising=False)
    assert adapters._available_host_bytes() is None

    with pytest.raises(EngineError) as unknown_memory:
        adapters._check_adapter_memory(20 * 1024**3, "cpu", object())
    assert unknown_memory.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert unknown_memory.value.details == {
        "estimatedBytes": 20 * 1024**3,
        "availableCpuBytes": None,
        "memoryMeasurementAvailable": False,
    }


def test_adapter_memory_preflight_uses_measured_psutil_available_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    import alter_engine.family_adapters as adapters

    available = 1 * 1024**3
    psutil_stub = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=available))
    monkeypatch.setitem(sys.modules, "psutil", psutil_stub)

    def unavailable_sysconf(_name: str) -> int:
        raise OSError("sysconf is unavailable")

    monkeypatch.setattr(adapters.os, "sysconf", unavailable_sysconf, raising=False)
    assert adapters._available_host_bytes() == available

    with pytest.raises(EngineError) as low_memory:
        adapters._check_adapter_memory(2 * 1024**3, "cpu", object())
    assert low_memory.value.code == "MEMORY_BUDGET_EXCEEDED"
    assert low_memory.value.details == {
        "estimatedBytes": 2 * 1024**3,
        "availableCpuBytes": available,
    }


def test_adapter_memory_preflight_prefers_valid_sysconf_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    import alter_engine.family_adapters as adapters

    psutil_stub = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=8 * 1024**3))
    monkeypatch.setitem(sys.modules, "psutil", psutil_stub)
    values = {"SC_AVPHYS_PAGES": 4, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(adapters.os, "sysconf", lambda name: values[name], raising=False)

    assert adapters._available_host_bytes() == 16_384


def test_capture_budget_rejects_hook_output_before_cpu_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import alter_engine.family_adapters as adapters

    class Handle:
        def remove(self) -> None:
            return None

    class Module:
        def __init__(self) -> None:
            self.callback = None

        def register_forward_hook(self, callback: object) -> Handle:
            self.callback = callback
            return Handle()

    class Model:
        config = SimpleNamespace(num_hidden_layers=1, num_attention_heads=1)

        def __init__(self) -> None:
            self.hook = Module()

        def parameters(self) -> list[object]:
            return iter([SimpleNamespace(device=torch.device("cpu"))])

        def __call__(self, _input_ids: object, **_kwargs: object) -> object:
            assert self.hook.callback is not None
            oversized_meta_tensor = torch.empty((MAX_VERIFY_CAPTURE_BYTES // 4 + 1,), device="meta")
            self.hook.callback(self.hook, (), oversized_meta_tensor)
            return object()

    def fail_copy(*_args: object, **_kwargs: object) -> object:
        pytest.fail("hook capture copied to CPU before checking its budget")

    monkeypatch.setattr(adapters, "_as_tensor", fail_copy)
    with pytest.raises(EngineError, match="verification memory limit"):
        _capture_canonical(Model(), torch.ones((1, 1), dtype=torch.long), (HookBinding("embed", "module-output", "hook"),), torch)


def test_capture_size_arithmetic_is_bounded_without_allocating_tensor() -> None:
    with pytest.raises(EngineError, match="verification memory limit"):
        _preflight_capture_bytes(MAX_VERIFY_CAPTURE_BYTES // 4 + 1, 0, "logits")


def test_family_loader_rejects_remote_url_before_transformers_loading() -> None:
    with pytest.raises(EngineError) as remote:
        GPT2_ADAPTER.load_local("https://example.com/model")
    assert remote.value.code == "INVALID_REQUEST"


def test_family_verification_bounds_prompt_size_and_rejects_nonfinite_tolerance() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=16,
        n_positions=256,
        n_ctx=256,
        n_embd=8,
        n_layer=1,
        n_head=2,
    )).eval()

    with pytest.raises(EngineError) as oversized_prompt:
        GPT2_ADAPTER.verify_pair(model, model, torch.ones((1, 129), dtype=torch.long))
    assert oversized_prompt.value.code == "MEMORY_BUDGET_EXCEEDED"

    with pytest.raises(EngineError) as invalid_tolerance:
        GPT2_ADAPTER.verify_pair(model, model, torch.ones((1, 1), dtype=torch.long), absolute_tolerance=float("nan"))
    assert invalid_tolerance.value.code == "INVALID_REQUEST"
