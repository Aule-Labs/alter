"""Native local family loaders, canonical hook parity, and intervention paths.

Fixture parity and experiment support are separate gates. A family advertises
interventions only when a real local experiment test exercises the declared
module path; fixture parity alone never claims pretrained-checkpoint support.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .errors import EngineError
from .metadata_reader import inspect_model_metadata
from .model_spec import CANONICAL_HOOK_NAMES

MAX_ADAPTER_CPU_BYTES = 32 * 1024**3
MAX_VERIFY_CAPTURE_BYTES = 256 * 1024 * 1024
MAX_VERIFY_ATTENTION_BYTES = 128 * 1024 * 1024
MAX_VERIFY_BATCH_SIZE = 1
MAX_VERIFY_SEQUENCE_TOKENS = 128

if TYPE_CHECKING:
    from .model_spec import ModelSpec

CaptureSite = Literal["module-input", "module-output", "model-output"]


@dataclass(frozen=True)
class HookBinding:
    """One canonical hook's path and capture rule for a family."""

    name: str
    site: CaptureSite
    module_path: str | None = None
    layer_scoped: bool = False
    tuple_index: int | None = None
    output_field: str | None = None


@dataclass(frozen=True)
class InterventionPaths:
    """Explicit native module paths used by supported family interventions."""

    block_collection: str
    attention: str
    mlp: str
    mlp_channel: str


@dataclass(frozen=True)
class VerifyResult:
    """Numerical comparison of a loaded adapter with a reference model."""

    schema_version: str
    family_id: str
    model_type: str
    max_abs_logit_difference: float
    top_k: int
    top_k_agreement: float
    hook_max_abs_differences: dict[str, float]
    absolute_tolerance: float
    passed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "familyId": self.family_id,
            "modelType": self.model_type,
            "maxAbsLogitDifference": self.max_abs_logit_difference,
            "topK": self.top_k,
            "topKAgreement": self.top_k_agreement,
            "hookMaxAbsDifferences": dict(self.hook_max_abs_differences),
            "absoluteTolerance": self.absolute_tolerance,
            "passed": self.passed,
        }


class FamilyAdapter(Protocol):
    family_id: str
    model_types: tuple[str, ...]
    hook_bindings: tuple[HookBinding, ...]

    @property
    def hooks(self) -> dict[str, HookBinding]: ...

    def detect(self, spec: ModelSpec | dict[str, Any]) -> bool: ...

    def load_local(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        max_model_bytes: int = 10 * 1024**3,
    ) -> Any: ...

    def load(self, weights: str | Path, *, device: str = "cpu", max_model_bytes: int = 10 * 1024**3) -> Any: ...

    def verify(self, reference: Any, candidate: Any, input_ids: Any, *, top_k: int = 5, absolute_tolerance: float = 1e-6) -> VerifyResult: ...

    def verify_pair(
        self,
        reference: Any,
        candidate: Any,
        input_ids: Any,
        *,
        top_k: int = 5,
        absolute_tolerance: float = 1e-6,
    ) -> VerifyResult: ...


GPT2_HOOK_BINDINGS = (
    HookBinding("embed", "module-output", "transformer.drop"),
    HookBinding("resid_pre", "module-input", "transformer.h.{layer}", layer_scoped=True),
    HookBinding("attn_in", "module-output", "transformer.h.{layer}.ln_1", layer_scoped=True),
    HookBinding("attn_out", "module-output", "transformer.h.{layer}.attn", layer_scoped=True, tuple_index=0),
    HookBinding("attn_pattern", "model-output", output_field="attentions"),
    HookBinding("mlp_in", "module-output", "transformer.h.{layer}.ln_2", layer_scoped=True),
    HookBinding("mlp_out", "module-output", "transformer.h.{layer}.mlp", layer_scoped=True),
    HookBinding("resid_post", "module-output", "transformer.h.{layer}", layer_scoped=True, tuple_index=0),
    HookBinding("ln_final", "module-output", "transformer.ln_f"),
    HookBinding("logits", "model-output", output_field="logits"),
)

LLAMA_STYLE_HOOK_BINDINGS = (
    HookBinding("embed", "module-output", "model.embed_tokens"),
    HookBinding("resid_pre", "module-input", "model.layers.{layer}", layer_scoped=True),
    HookBinding("attn_in", "module-output", "model.layers.{layer}.input_layernorm", layer_scoped=True),
    HookBinding("attn_out", "module-output", "model.layers.{layer}.self_attn", layer_scoped=True, tuple_index=0),
    HookBinding("attn_pattern", "model-output", output_field="attentions"),
    HookBinding("mlp_in", "module-output", "model.layers.{layer}.post_attention_layernorm", layer_scoped=True),
    HookBinding("mlp_out", "module-output", "model.layers.{layer}.mlp", layer_scoped=True),
    HookBinding("resid_post", "module-output", "model.layers.{layer}", layer_scoped=True, tuple_index=0),
    HookBinding("ln_final", "module-output", "model.norm"),
    HookBinding("logits", "model-output", output_field="logits"),
)

GPT_NEOX_HOOK_BINDINGS = (
    HookBinding("embed", "module-output", "gpt_neox.embed_in"),
    HookBinding("resid_pre", "module-input", "gpt_neox.layers.{layer}", layer_scoped=True),
    HookBinding("attn_in", "module-output", "gpt_neox.layers.{layer}.input_layernorm", layer_scoped=True),
    HookBinding("attn_out", "module-output", "gpt_neox.layers.{layer}.attention", layer_scoped=True, tuple_index=0),
    HookBinding("attn_pattern", "model-output", output_field="attentions"),
    HookBinding("mlp_in", "module-output", "gpt_neox.layers.{layer}.post_attention_layernorm", layer_scoped=True),
    HookBinding("mlp_out", "module-output", "gpt_neox.layers.{layer}.mlp", layer_scoped=True),
    HookBinding("resid_post", "module-output", "gpt_neox.layers.{layer}", layer_scoped=True, tuple_index=0),
    HookBinding("ln_final", "module-output", "gpt_neox.final_layer_norm"),
    HookBinding("logits", "model-output", output_field="logits"),
)


def _fail(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


def _spec_value(spec: Any, mapping_name: str, attribute_name: str) -> Any:
    if isinstance(spec, dict):
        return spec.get(mapping_name)
    return getattr(spec, attribute_name, None)


def _normal_family(spec: Any) -> tuple[str, str | None]:
    family_id = _spec_value(spec, "familyId", "family_id")
    model_type = _spec_value(spec, "modelType", "model_type")
    if not isinstance(model_type, str):
        model_type = None
    aliases = {
        "gpt2": "gpt2",
        "gpt-neox": "gpt_neox",
        "gpt_neox": "gpt_neox",
        "pythia": "pythia",
        "llama": "llama",
        "mistral": "mistral",
        "qwen2": "qwen2",
        "qwen2-moe": "qwen2_moe",
        "qwen2_moe": "qwen2_moe",
        "mixtral": "mixtral",
    }
    if isinstance(family_id, str) and family_id in aliases.values():
        return family_id, model_type
    raw_key = model_type.strip().casefold().replace("_", "-") if model_type else "unknown"
    normalized = aliases.get(raw_key, "unknown")
    return normalized, model_type


def _resolve_module(root: Any, path: str) -> Any:
    current = root
    for part in path.split("."):
        if part.isdigit():
            current = current[int(part)]
        else:
            current = getattr(current, part)
    return current


def _as_tensor(value: Any, torch: Any, *, tuple_index: int | None = None) -> Any:
    if tuple_index is not None:
        if isinstance(value, (tuple, list)):
            if len(value) <= tuple_index:
                raise _fail("ADAPTER_VERIFY_FAILED", "A canonical hook returned a different tuple shape.", tupleIndex=tuple_index)
            value = value[tuple_index]
        elif tuple_index != 0:
            raise _fail("ADAPTER_VERIFY_FAILED", "A canonical hook returned a tensor where a tuple was expected.", tupleIndex=tuple_index)
    if not isinstance(value, torch.Tensor):
        raise _fail("ADAPTER_VERIFY_FAILED", "A canonical hook did not produce a tensor.")
    return value.detach().to(device="cpu", dtype=torch.float32)


def _preflight_capture_bytes(numel: int, captured_bytes: int, capture_key: str) -> int:
    """Check the float32 CPU copy size before `_as_tensor` allocates it."""

    projected = numel * 4
    if numel < 0 or captured_bytes < 0 or captured_bytes + projected > MAX_VERIFY_CAPTURE_BYTES:
        raise _fail(
            "MEMORY_BUDGET_EXCEEDED",
            "Canonical hook captures exceed the family verification memory limit.",
            hook=capture_key,
            captureBytes=captured_bytes + projected,
            maxCaptureBytes=MAX_VERIFY_CAPTURE_BYTES,
        )
    return projected


def _estimate_load_bytes(model_spec: dict[str, Any], tensor_bytes: Any) -> int:
    """Bound model construction from validated config dimensions and tensor headers."""

    def required(name: str) -> int:
        value = model_spec.get(name)
        if type(value) is not int or value <= 0:
            raise _fail("MODEL_INVALID", "Family adapter config is missing a positive model dimension.", field=name)
        return value

    layers = required("numLayers")
    hidden = required("hiddenSize")
    heads = required("numAttentionHeads")
    vocab = required("vocabSize")
    head_dim = model_spec.get("headDim")
    head_dim = hidden // heads if head_dim is None and hidden % heads == 0 else head_dim
    if type(head_dim) is not int or head_dim <= 0:
        raise _fail("MODEL_INVALID", "Family adapter config has an invalid attention head dimension.")
    kv_heads = model_spec.get("numKvHeads")
    kv_heads = heads if kv_heads is None else kv_heads
    if type(kv_heads) is not int or kv_heads <= 0 or kv_heads > heads or heads % kv_heads != 0:
        raise _fail("MODEL_INVALID", "Family adapter config has an invalid grouped-query attention layout.")
    intermediate = model_spec.get("intermediateSize")
    intermediate = hidden * 4 if intermediate is None else intermediate
    if type(intermediate) is not int or intermediate <= 0:
        raise _fail("MODEL_INVALID", "Family adapter config has an invalid MLP dimension.")
    context = model_spec.get("maxPositionEmbeddings") or 0
    if type(context) is not int or context < 0:
        raise _fail("MODEL_INVALID", "Family adapter config has an invalid context dimension.")

    query_width = heads * head_dim
    kv_width = kv_heads * head_dim
    # Upper bound includes two vocabulary projections, optional position
    # embeddings, four MLP projections, and the largest plausible Q/K/V/O set.
    parameter_upper_bound = (
        2 * vocab * hidden
        + context * hidden
        + layers * (2 * hidden * query_width + 2 * hidden * kv_width + 4 * hidden * intermediate + 8 * hidden)
    )
    if tensor_bytes is not None and (type(tensor_bytes) is not int or tensor_bytes < 0):
        raise _fail("MODEL_INVALID", "Safetensors metadata reported an invalid aggregate tensor byte count.")
    input_bytes = 0 if tensor_bytes is None else tensor_bytes
    # Reserve room for a float32-equivalent parameter allocation and one
    # temporary loader/state-dict copy before converting or moving weights.
    return max(parameter_upper_bound * 4, input_bytes) * 2


def _psutil_available_bytes() -> int | None:
    try:
        import psutil
    except (ImportError, OSError):
        return None
    try:
        available = psutil.virtual_memory().available
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None
    return available if type(available) is int and available > 0 else None


def _sysconf_available_bytes() -> int | None:
    try:
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if type(available_pages) is int and type(page_size) is int and available_pages > 0 and page_size > 0:
            return available_pages * page_size
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return None


def _available_host_bytes() -> int | None:
    """Return measured available RAM, or None when the host cannot report it."""

    sysconf_bytes = _sysconf_available_bytes()
    if sysconf_bytes is not None:
        return sysconf_bytes
    return _psutil_available_bytes()


def _check_adapter_memory(estimated_bytes: int, device_name: str, torch: Any) -> None:
    del torch
    if device_name != "cpu":
        raise _fail(
            "BACKEND_UNAVAILABLE",
            "Native model loading is CPU-only; CUDA, MPS, and MLX are disabled.",
            device=device_name,
        )
    measured_host_available = _available_host_bytes()
    if measured_host_available is None:
        raise _fail(
            "MEMORY_BUDGET_EXCEEDED",
            "Available host memory could not be measured, so family model loading is blocked.",
            estimatedBytes=estimated_bytes,
            availableCpuBytes=None,
            memoryMeasurementAvailable=False,
        )
    host_available = min(measured_host_available, MAX_ADAPTER_CPU_BYTES)
    if estimated_bytes > host_available:
        raise _fail(
            "MEMORY_BUDGET_EXCEEDED",
            "Estimated model construction memory exceeds the available host-memory budget.",
            estimatedBytes=estimated_bytes,
            availableCpuBytes=host_available,
        )


def _capture_canonical(model: Any, input_ids: Any, bindings: tuple[HookBinding, ...], torch: Any) -> tuple[Any, dict[str, Any]]:
    captures: dict[str, Any] = {}
    handles: list[Any] = []
    captured_bytes = 0

    def record(capture_key: str, value: Any, *, tuple_index: int | None = None) -> None:
        nonlocal captured_bytes
        candidate = value
        if tuple_index is not None and isinstance(candidate, (tuple, list)):
            if len(candidate) <= tuple_index:
                raise _fail("ADAPTER_VERIFY_FAILED", "A canonical hook returned a different tuple shape.", tupleIndex=tuple_index)
            candidate = candidate[tuple_index]
        if not isinstance(candidate, torch.Tensor):
            raise _fail("ADAPTER_VERIFY_FAILED", "A canonical hook did not produce a tensor.")
        _preflight_capture_bytes(int(candidate.numel()), captured_bytes, capture_key)
        tensor = _as_tensor(value, torch, tuple_index=tuple_index)
        tensor_bytes = int(tensor.numel()) * int(tensor.element_size())
        if captured_bytes + tensor_bytes > MAX_VERIFY_CAPTURE_BYTES:
            raise _fail(
                "MEMORY_BUDGET_EXCEEDED",
                "Canonical hook captures exceed the family verification memory limit.",
                captureBytes=captured_bytes + tensor_bytes,
                maxCaptureBytes=MAX_VERIFY_CAPTURE_BYTES,
            )
        captures[capture_key] = tensor
        captured_bytes += tensor_bytes

    try:
        batch_size, sequence_length = (int(item) for item in input_ids.shape)
        if batch_size > MAX_VERIFY_BATCH_SIZE or sequence_length > MAX_VERIFY_SEQUENCE_TOKENS:
            raise _fail(
                "MEMORY_BUDGET_EXCEEDED",
                "Family verification inputs exceed the batch or sequence limit.",
                batchSize=batch_size,
                maxBatchSize=MAX_VERIFY_BATCH_SIZE,
                sequenceLength=sequence_length,
                maxSequenceTokens=MAX_VERIFY_SEQUENCE_TOKENS,
            )
        config = getattr(model, "config", None)
        layer_count = int(getattr(config, "num_hidden_layers", getattr(config, "n_layer", 1)))
        head_count = int(getattr(config, "num_attention_heads", getattr(config, "n_head", 1)))
        attention_bytes = batch_size * layer_count * head_count * sequence_length * sequence_length * 4
        if attention_bytes > MAX_VERIFY_ATTENTION_BYTES:
            raise _fail(
                "MEMORY_BUDGET_EXCEEDED",
                "Attention-pattern verification output exceeds the family verification memory limit.",
                attentionBytes=attention_bytes,
                maxAttentionBytes=MAX_VERIFY_ATTENTION_BYTES,
            )
        for binding in bindings:
            if binding.site == "model-output":
                continue
            if binding.module_path is None:
                raise _fail("ADAPTER_VERIFY_FAILED", "A module hook has no module path.", hook=binding.name)
            paths = (
                (layer, binding.module_path.format(layer=layer))
                for layer in range(int(getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 1))))
            ) if binding.layer_scoped else ((None, binding.module_path),)
            for layer, path in paths:
                key = f"{binding.name}:{layer}" if layer is not None else binding.name
                module = _resolve_module(model, path)
                if binding.site == "module-input":
                    def capture_input(_module: Any, inputs: Any, *, capture_key: str = key) -> None:
                        if not isinstance(inputs, (tuple, list)) or not inputs:
                            raise _fail("ADAPTER_VERIFY_FAILED", "A canonical pre-hook received no positional tensor.", hook=capture_key)
                        record(capture_key, inputs[0])
                    handles.append(module.register_forward_pre_hook(capture_input))
                else:
                    def capture_output(_module: Any, _inputs: Any, output: Any, *, capture_key: str = key, index: int | None = binding.tuple_index) -> None:
                        record(capture_key, output, tuple_index=index)
                    handles.append(module.register_forward_hook(capture_output))
        device = next(model.parameters()).device
        with torch.inference_mode():
            output = model(input_ids.to(device), use_cache=False, output_attentions=True)
        for binding in bindings:
            if binding.site != "model-output":
                continue
            value = getattr(output, binding.output_field, None)
            if binding.name == "attn_pattern":
                if value is None:
                    raise _fail("ADAPTER_VERIFY_FAILED", "The model did not return attention patterns.")
                for layer, pattern in enumerate(value):
                    record(f"{binding.name}:{layer}", pattern)
            else:
                record(binding.name, value)
        return captures["logits"], captures
    finally:
        for handle in handles:
            handle.remove()


@dataclass(frozen=True)
class TransformersFamilyAdapter:
    """Conservative Transformers family loader with explicit hook bindings."""

    family_id: str = "gpt2"
    model_types: tuple[str, ...] = ("gpt2",)
    hook_bindings: tuple[HookBinding, ...] = GPT2_HOOK_BINDINGS
    accepted_family_ids: tuple[str, ...] = ("gpt2",)
    status: str = "parity-fixture-verified"
    intervention_paths: InterventionPaths | None = None
    supported_interventions: tuple[str, ...] = ()

    @property
    def hooks(self) -> dict[str, HookBinding]:
        """Return the canonical-name-to-family-binding table."""

        return {binding.name: binding for binding in self.hook_bindings}

    def intervention_module(self, model: Any, layer: int, target: str) -> Any:
        """Resolve one explicitly configured intervention target for this family."""

        paths = self.intervention_paths
        if paths is None:
            raise _fail(
                "OPERATION_UNSUPPORTED",
                "This family has no verified native intervention paths.",
                familyId=self.family_id,
            )
        if type(layer) is not int or layer < 0:
            raise _fail("INVALID_REQUEST", "A non-negative layer index is required for this intervention.")
        path = getattr(paths, target, None)
        if not isinstance(path, str) or not path:
            raise _fail("OPERATION_UNSUPPORTED", "The requested intervention target is not available for this family.", familyId=self.family_id, target=target)
        try:
            blocks = _resolve_module(model, paths.block_collection)
            if layer >= len(blocks):
                raise _fail("INVALID_REQUEST", "Intervention layer is outside the model.", layer=layer, layerCount=len(blocks))
            return _resolve_module(blocks[layer], path)
        except EngineError:
            raise
        except Exception as exc:
            raise _fail("OPERATION_UNSUPPORTED", "The model does not expose the configured family intervention path.", familyId=self.family_id, target=target, reason=str(exc)) from exc

    def detect(self, spec: ModelSpec | dict[str, Any]) -> bool:
        family_id, model_type = _normal_family(spec)
        normalized_model_type = model_type.casefold().replace("-", "_") if model_type else None
        return family_id in self.accepted_family_ids and (normalized_model_type is None or normalized_model_type in self.model_types)

    def load_local(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        max_model_bytes: int = 10 * 1024**3,
    ) -> Any:
        if device != "cpu":
            raise _fail(
                "BACKEND_UNAVAILABLE",
                "Native model loading is CPU-only; CUDA, MPS, and MLX are disabled.",
                device=device,
            )
        raw_path = str(model_path)
        if raw_path.strip().lower().startswith(("http://", "https://")):
            raise _fail("INVALID_REQUEST", "Family adapters accept local model paths only.")
        if type(max_model_bytes) is not int or max_model_bytes <= 0:
            raise _fail("INVALID_REQUEST", "max_model_bytes must be a positive integer.")
        path = Path(raw_path).expanduser()
        if not path.exists():
            raise _fail("MODEL_INVALID", "The selected local model path does not exist.")
        report = inspect_model_metadata(path, max_model_bytes=max_model_bytes)
        model_spec = report["spec"]
        model_type = model_spec.get("modelType")
        if model_type not in self.model_types:
            raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "The selected family adapter does not match this config.", familyId=self.family_id, modelType=model_type)
        estimated_bytes = _estimate_load_bytes(model_spec, report.get("tensorBytes"))
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM
        except ImportError as exc:
            raise _fail("BACKEND_UNAVAILABLE", "Native family adapters require the optional PyTorch and Transformers packages.") from exc
        try:
            _check_adapter_memory(estimated_bytes, device, torch)
            config = AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
            if getattr(config, "model_type", None) not in self.model_types:
                raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "The selected family adapter does not match this config.", familyId=self.family_id, modelType=getattr(config, "model_type", None))
            model = AutoModelForCausalLM.from_pretrained(
                str(path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                attn_implementation="eager",
            )
            model.to(torch.device(device))
            model.eval()
            return model
        except EngineError:
            raise
        except Exception as exc:
            raise _fail("MODEL_INVALID", "Could not load local Safetensors weights with remote code disabled.", familyId=self.family_id, reason=str(exc)) from exc

    def load(self, weights: str | Path, *, device: str = "cpu", max_model_bytes: int = 10 * 1024**3) -> Any:
        """Load a bounded local Safetensors model without model-supplied code.

        Metadata dimensions and tensor headers are checked against the host
        budget before Transformers constructs the model. Passing this gate does
        not elevate fixture parity to pretrained checkpoint support.
        """

        return self.load_local(weights, device=device, max_model_bytes=max_model_bytes)

    def verify_pair(
        self,
        reference: Any,
        candidate: Any,
        input_ids: Any,
        *,
        top_k: int = 5,
        absolute_tolerance: float = 1e-6,
    ) -> VerifyResult:
        if type(top_k) is not int or top_k < 1:
            raise _fail("INVALID_REQUEST", "top_k must be a positive integer.")
        if not isinstance(absolute_tolerance, (int, float)) or not math.isfinite(absolute_tolerance) or absolute_tolerance < 0:
            raise _fail("INVALID_REQUEST", "absolute_tolerance must be non-negative.")
        try:
            import torch
        except ImportError as exc:
            raise _fail("BACKEND_UNAVAILABLE", "Family parity checks require PyTorch.") from exc
        if (
            not isinstance(input_ids, torch.Tensor)
            or input_ids.ndim != 2
            or input_ids.dtype not in {torch.int32, torch.int64}
            or input_ids.shape[0] < 1
            or input_ids.shape[1] < 1
        ):
            raise _fail("INVALID_REQUEST", "input_ids must be a non-empty two-dimensional integer tensor.")
        ref_logits, ref_hooks = _capture_canonical(reference, input_ids, self.hook_bindings, torch)
        actual_logits, actual_hooks = _capture_canonical(candidate, input_ids, self.hook_bindings, torch)
        if ref_hooks.keys() != actual_hooks.keys():
            raise _fail("ADAPTER_VERIFY_FAILED", "Reference and candidate canonical hook sets differ.")
        max_logit_error = float((ref_logits - actual_logits).abs().max().item())
        k = min(top_k, int(ref_logits.shape[-1]))
        ref_top = torch.topk(ref_logits, k=k, dim=-1).indices.sort(dim=-1).values
        actual_top = torch.topk(actual_logits, k=k, dim=-1).indices.sort(dim=-1).values
        agreement = float((ref_top == actual_top).all(dim=-1).float().mean().item())
        hook_errors = {
            key: float((ref_hooks[key] - actual_hooks[key]).abs().max().item())
            for key in sorted(ref_hooks)
        }
        passed = max_logit_error <= absolute_tolerance and all(value <= absolute_tolerance for value in hook_errors.values()) and agreement == 1.0
        config = getattr(candidate, "config", None)
        model_type = str(getattr(config, "model_type", "gpt2"))
        return VerifyResult(
            schema_version="1.0",
            family_id=self.family_id,
            model_type=model_type,
            max_abs_logit_difference=max_logit_error,
            top_k=k,
            top_k_agreement=agreement,
            hook_max_abs_differences=hook_errors,
            absolute_tolerance=float(absolute_tolerance),
            passed=passed,
        )

    def verify(
        self,
        reference: Any,
        candidate: Any,
        input_ids: Any,
        *,
        top_k: int = 5,
        absolute_tolerance: float = 1e-6,
    ) -> VerifyResult:
        """Compare a local candidate with a fixed Transformers reference."""

        return self.verify_pair(reference, candidate, input_ids, top_k=top_k, absolute_tolerance=absolute_tolerance)


GPT2_ADAPTER = TransformersFamilyAdapter(
    intervention_paths=InterventionPaths(
        block_collection="transformer.h",
        attention="attn",
        mlp="mlp",
        mlp_channel="mlp.c_fc",
    ),
    supported_interventions=(
        "mlp-channel-ablation",
        "attention-head-ablation",
        "layer-contribution-ablation",
        "activation-scaling",
        "weight-masking",
    ),
)
LLAMA_ADAPTER = TransformersFamilyAdapter(
    family_id="llama",
    model_types=("llama",),
    hook_bindings=LLAMA_STYLE_HOOK_BINDINGS,
    accepted_family_ids=("llama",),
    intervention_paths=InterventionPaths(
        block_collection="model.layers",
        attention="self_attn",
        mlp="mlp",
        mlp_channel="mlp.up_proj",
    ),
    supported_interventions=(
        "mlp-channel-ablation",
        "layer-contribution-ablation",
        "activation-scaling",
        "weight-masking",
    ),
)
MISTRAL_ADAPTER = TransformersFamilyAdapter(
    family_id="mistral",
    model_types=("mistral",),
    hook_bindings=LLAMA_STYLE_HOOK_BINDINGS,
    accepted_family_ids=("mistral",),
)
QWEN2_ADAPTER = TransformersFamilyAdapter(
    family_id="qwen2",
    model_types=("qwen2",),
    hook_bindings=LLAMA_STYLE_HOOK_BINDINGS,
    accepted_family_ids=("qwen2",),
)
GPT_NEOX_ADAPTER = TransformersFamilyAdapter(
    family_id="gpt_neox",
    model_types=("gpt_neox",),
    hook_bindings=GPT_NEOX_HOOK_BINDINGS,
    accepted_family_ids=("gpt_neox", "pythia"),
)
REGISTERED_ADAPTERS: tuple[FamilyAdapter, ...] = (
    GPT2_ADAPTER,
    LLAMA_ADAPTER,
    MISTRAL_ADAPTER,
    QWEN2_ADAPTER,
    GPT_NEOX_ADAPTER,
)


def detect_adapter(spec: ModelSpec | dict[str, Any]) -> FamilyAdapter | None:
    """Return the single family adapter that claims a normalized ModelSpec."""

    matches = [adapter for adapter in REGISTERED_ADAPTERS if adapter.detect(spec)]
    if len(matches) > 1:
        raise _fail("MODEL_ADAPTER_AMBIGUOUS", "More than one native family adapter matches this ModelSpec.")
    return matches[0] if matches else None


def adapter_status_report() -> list[dict[str, Any]]:
    """Return fixture and explicitly tested intervention status per family."""

    def hook_names(adapter: FamilyAdapter) -> list[str]:
        names = tuple(binding.name for binding in adapter.hook_bindings)
        if len(set(names)) != len(names) or set(names) != set(CANONICAL_HOOK_NAMES):
            raise _fail("MODEL_ADAPTER_INVALID", "A registered family adapter does not implement the shared canonical hook contract.", familyId=adapter.family_id)
        return list(names)

    return [
        {
            "familyId": adapter.family_id,
            "modelTypes": list(adapter.model_types),
            "status": getattr(adapter, "status", "in-progress"),
            "canonicalHooks": hook_names(adapter),
            "evidenceLevel": "deterministic-transformers-fixture",
            "pretrainedCheckpointParityVerified": False,
            "interventionsVerified": bool(adapter.supported_interventions),
        }
        for adapter in REGISTERED_ADAPTERS
    ]
