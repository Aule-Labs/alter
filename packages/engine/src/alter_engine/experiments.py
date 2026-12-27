from __future__ import annotations

import math
import random
import statistics
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .adapters import capabilities_for_architecture
from .errors import EngineError
from .family_adapters import detect_adapter
from .interpretability import ActivationCaptureSession, ActivationPatchSession
from .safetensors import inspect_model


def _fail(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


DEFAULT_BUDGET = {
    "maxModelBytes": 10 * 1024**3,
    "maxCpuBytes": 32 * 1024**3,
    "maxGpuBytes": 0,
    "maxContextTokens": 1024,
    "maxBatchSize": 1,
    "maxCandidateComponents": 32,
    "maxEvaluationExamples": 128,
    "maxForwardPasses": 256,
    "maxOperationMs": 30 * 60 * 1000,
    "maxConcurrentExperiments": 1,
}
MAX_SAFE_INTEGER = (1 << 53) - 1


def _budget(spec: dict[str, Any]) -> dict[str, int]:
    provided = spec.get("resourceBudget") or {}
    if not isinstance(provided, dict):
        raise _fail("INVALID_REQUEST", "resourceBudget must be an object.")
    result = DEFAULT_BUDGET | provided
    for key, value in result.items():
        if type(value) is not int or value < 0:
            raise _fail("INVALID_REQUEST", "Resource budget values must be non-negative integers.", field=key)
    for key in ("maxModelBytes", "maxCpuBytes", "maxContextTokens", "maxBatchSize", "maxEvaluationExamples", "maxForwardPasses", "maxOperationMs"):
        if result[key] == 0:
            raise _fail("INVALID_REQUEST", "This resource budget must be greater than zero.", field=key)
    return result


def _check_cancel(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _fail("EXPERIMENT_CANCELLED", "Experiment was cancelled.")


def _model_runtime(model: Any) -> dict[str, Any]:
    """Summarize the loaded model's actual placement and parameter dtypes."""

    parameters = list(model.parameters())
    devices = sorted({str(parameter.device) for parameter in parameters})
    dtypes = sorted({str(parameter.dtype).removeprefix("torch.") for parameter in parameters})
    return {
        "actualDevices": devices,
        "computeDtype": dtypes[0] if len(dtypes) == 1 else "mixed" if dtypes else "unknown",
        "parameterDtypes": dtypes,
    }


def _check_device_memory(device_name: str, estimated_bytes: int, budget: dict[str, int], torch: Any) -> None:
    """Keep the compatibility helper CPU-only without querying accelerator APIs."""

    del estimated_bytes, budget, torch
    _require_cpu_device(device_name)


def _require_cpu_device(device_name: str) -> None:
    """Reject all accelerator requests before loading a model or probing hardware."""

    if device_name != "cpu":
        raise _fail(
            "BACKEND_UNAVAILABLE",
            "Native inference and experiments are CPU-only; CUDA, MPS, and MLX are disabled.",
            device=device_name,
        )


def _select_positions(tensor: Any, positions: list[int] | None, seq_length: int, tensor_name: str) -> Any:
    if positions is None:
        return tensor
    if not isinstance(positions, list) or any(type(pos) is not int or pos < 0 or pos >= seq_length for pos in positions):
        raise _fail("INVALID_REQUEST", "tokenPositions must contain valid input token indices.", tensor=tensor_name)
    if not positions:
        raise _fail("INVALID_REQUEST", "tokenPositions cannot be empty.", tensor=tensor_name)
    return tensor[:, positions, ...]


def _install_intervention(model: Any, spec: dict[str, Any], torch: Any, family_adapter: Any | None = None) -> list[Any]:
    kind = spec.get("kind")
    model_type = getattr(getattr(model, "config", None), "model_type", "gpt2")
    family_adapter = family_adapter or detect_adapter({"modelType": model_type})
    if family_adapter is None or kind not in getattr(family_adapter, "supported_interventions", ()):
        raise _fail(
            "OPERATION_UNSUPPORTED",
            "The requested intervention is not verified for this model family.",
            architecture=model_type,
            kind=kind,
        )
    if kind == "weight-masking":
        return [_install_weight_mask(model, spec, torch)]
    layer = spec.get("layer")
    if type(layer) is not int or layer < 0:
        raise _fail("INVALID_REQUEST", "A non-negative layer index is required for this intervention.")
    token_positions = spec.get("tokenPositions")
    if token_positions is not None and (
        not isinstance(token_positions, list)
        or not token_positions
        or any(type(pos) is not int or pos < 0 for pos in token_positions)
    ):
        raise _fail("INVALID_REQUEST", "tokenPositions must be a non-empty list of non-negative token indices.")
    hooks = []

    def replace_first(output: Any, transform: Callable[[Any], Any]) -> Any:
        if isinstance(output, tuple):
            return (transform(output[0]), *output[1:])
        if isinstance(output, list):
            return [transform(output[0]), *output[1:]]
        return transform(output)

    if kind == "mlp-channel-ablation":
        neuron = spec.get("neuron")
        module = family_adapter.intervention_module(model, layer, "mlp_channel")
        if module is None or type(neuron) is not int or neuron < 0:
            raise _fail("INVALID_REQUEST", "mlp-channel-ablation requires a valid MLP neuron index.")

        def zero_channel(_module: Any, _inputs: Any, output: Any) -> Any:
            if output.ndim != 3 or neuron >= output.shape[-1]:
                raise _fail("INVALID_REQUEST", "The requested neuron index is outside the MLP intermediate dimension.", neuron=neuron)
            _select_positions(output, token_positions, output.shape[1], "mlp.c_fc")
            result = output.clone()
            if token_positions is None:
                result[..., neuron] = 0
            else:
                result[:, token_positions, neuron] = 0
            return result

        hooks.append(module.register_forward_hook(zero_channel))

    elif kind == "attention-head-ablation":
        if family_adapter.family_id != "gpt2":
            raise _fail("OPERATION_UNSUPPORTED", "Attention-head ablation is only verified for GPT-2's fused q/k/v projection.", familyId=family_adapter.family_id)
        head = spec.get("head")
        module = getattr(family_adapter.intervention_module(model, layer, "attention"), "c_attn", None)
        config = getattr(model, "config", None)
        hidden_size = getattr(config, "n_embd", None)
        head_count = getattr(config, "n_head", None)
        if module is None or type(head) is not int or type(hidden_size) is not int or type(head_count) is not int:
            raise _fail("INVALID_REQUEST", "attention-head-ablation is unsupported for this GPT-2 attention module.")
        if head < 0 or head >= head_count or hidden_size % head_count:
            raise _fail("INVALID_REQUEST", "Attention head index is outside the model configuration.", head=head, headCount=head_count)
        head_width = hidden_size // head_count
        value_start = 2 * hidden_size + head * head_width
        value_end = value_start + head_width

        def zero_value_head(_module: Any, _inputs: Any, output: Any) -> Any:
            if output.ndim != 3 or output.shape[-1] != 3 * hidden_size:
                raise _fail("OPERATION_UNSUPPORTED", "GPT-2 q/k/v projection shape differs from the supported fused layout.")
            result = output.clone()
            if token_positions is None:
                result[:, :, value_start:value_end] = 0
            else:
                if any(pos >= output.shape[1] for pos in token_positions):
                    raise _fail("INVALID_REQUEST", "tokenPositions contains an index outside the input sequence.")
                result[:, token_positions, value_start:value_end] = 0
            return result

        hooks.append(module.register_forward_hook(zero_value_head))

    elif kind in ("layer-contribution-ablation", "activation-scaling"):
        component = spec.get("component")
        if component not in ("attn", "mlp"):
            raise _fail("INVALID_REQUEST", "component must be `attn` or `mlp` for this intervention.")
        target = "attention" if component == "attn" else "mlp"
        module = family_adapter.intervention_module(model, layer, target)
        if module is None:
            raise _fail("OPERATION_UNSUPPORTED", "The selected family component is unavailable.", component=component, familyId=family_adapter.family_id)
        scale = 0.0
        if kind == "activation-scaling":
            scale = spec.get("scale")
            if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale) or abs(scale) > 100:
                raise _fail("INVALID_REQUEST", "activation-scaling requires a finite scale between -100 and 100.")
            scale = float(scale)

        def transform(output: Any, sequence_length: int) -> Any:
            if not isinstance(output, torch.Tensor) or output.ndim != 3:
                raise _fail("OPERATION_UNSUPPORTED", "Selected component did not return the expected [batch, sequence, hidden] tensor.")
            factor = scale if kind == "activation-scaling" else 0.0
            if token_positions is None:
                return output * factor
            if any(type(pos) is not int or pos < 0 or pos >= sequence_length for pos in token_positions):
                raise _fail("INVALID_REQUEST", "tokenPositions must contain valid input token indices.")
            if not token_positions:
                raise _fail("INVALID_REQUEST", "tokenPositions cannot be empty.")
            result = output.clone()
            result[:, token_positions, :] *= factor
            return result

        def component_hook(_module: Any, _inputs: Any, output: Any) -> Any:
            raw = output[0] if isinstance(output, (tuple, list)) else output
            sequence_length = raw.shape[1] if isinstance(raw, torch.Tensor) and raw.ndim == 3 else 0
            return replace_first(output, lambda value: transform(value, sequence_length))

        hooks.append(module.register_forward_hook(component_hook))
    else:
        raise _fail("OPERATION_UNSUPPORTED", "Unsupported intervention kind.", kind=kind)
    return hooks


class _WeightMaskHandle:
    def __init__(self, parameter: Any, index: int, original: Any, torch: Any) -> None:
        self._parameter = parameter
        self._index = index
        self._original = original
        self._torch = torch
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        with self._torch.no_grad():
            self._parameter.view(-1)[self._index].copy_(self._original)
        self._removed = True


def _install_weight_mask(model: Any, spec: dict[str, Any], torch: Any) -> _WeightMaskHandle:
    tensor_name = spec.get("tensorName")
    flat_index = spec.get("flatIndex")
    mask_value = spec.get("maskValue", 0.0)
    if not isinstance(tensor_name, str) or not tensor_name or len(tensor_name) > 512:
        raise _fail("INVALID_REQUEST", "weight-masking requires a tensorName of at most 512 characters.")
    if type(flat_index) is not int or flat_index < 0:
        raise _fail("INVALID_REQUEST", "weight-masking requires a non-negative flatIndex.")
    if isinstance(mask_value, bool) or not isinstance(mask_value, (int, float)) or not math.isfinite(mask_value) or not -100 <= mask_value <= 100:
        raise _fail("INVALID_REQUEST", "maskValue must be finite and between -100 and 100.")
    if "tokenPositions" in spec:
        raise _fail("INVALID_REQUEST", "tokenPositions is not valid for weight-masking.")

    parameters = dict(model.named_parameters())
    aliases = (tensor_name, f"transformer.{tensor_name}", tensor_name.removeprefix("transformer."))
    parameter = next((parameters[name] for name in aliases if name in parameters), None)
    if parameter is None:
        raise _fail("INVALID_REQUEST", "tensorName does not identify a supported model parameter.", tensorName=tensor_name)
    if not tensor_name.endswith(".weight") and not any(name.endswith(".weight") for name in aliases if name in parameters):
        raise _fail("INVALID_REQUEST", "weight-masking supports weight tensors only.", tensorName=tensor_name)
    if parameter.ndim < 2 or not parameter.is_contiguous():
        raise _fail("OPERATION_UNSUPPORTED", "weight-masking supports contiguous rank-2-or-higher parameters only.", tensorName=tensor_name)
    if flat_index >= parameter.numel():
        raise _fail("INVALID_REQUEST", "flatIndex is outside the selected weight tensor.", flatIndex=flat_index, elementCount=parameter.numel())

    flattened = parameter.view(-1)
    original = flattened[flat_index].detach().clone()
    with torch.no_grad():
        flattened[flat_index] = float(mask_value)
    return _WeightMaskHandle(parameter, flat_index, original, torch)


def _capture_summary(output: Any, torch: Any) -> dict[str, Any]:
    if not isinstance(output, torch.Tensor):
        raise _fail("OPERATION_UNSUPPORTED", "Selected activation did not return a tensor.")
    detached = output.detach()
    values = detached.to(dtype=torch.float64)
    if not torch.isfinite(values).all().item():
        raise _fail("INTERNAL_ERROR", "Captured activation contains non-finite values.")
    flat = values.reshape(-1)
    return {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype).removeprefix("torch."),
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "min": float(flat.min().item()),
        "max": float(flat.max().item()),
        "l2Norm": float(torch.linalg.vector_norm(flat).item()),
    }


def _install_captures(model: Any, captures: list[dict[str, Any]], store: dict[int, list[dict[str, Any]]], torch: Any) -> list[Any]:
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None:
        raise _fail("OPERATION_UNSUPPORTED", "Activation capture requires GPT-2 transformer blocks.")
    handles = []
    for index, capture in enumerate(captures):
        layer = capture.get("layer")
        component = capture.get("component")
        if type(layer) is not int or layer < 0 or layer >= len(blocks) or component not in ("attn", "mlp"):
            raise _fail("INVALID_REQUEST", "Each capture requires a valid GPT-2 layer and attn or mlp component.", captureIndex=index)
        module = getattr(blocks[layer], component, None)
        if module is None:
            raise _fail("OPERATION_UNSUPPORTED", "Selected activation location is unavailable.", layer=layer, component=component)

        def capture_hook(_module: Any, _inputs: Any, output: Any, capture_index: int = index) -> None:
            value = output[0] if isinstance(output, (tuple, list)) else output
            store[capture_index].append(_capture_summary(value, torch))

        handles.append(module.register_forward_hook(capture_hook))
    return handles


def _resolve_target(example: dict[str, Any], tokenizer: Any, vocab_size: int) -> tuple[int, str]:
    has_id = "targetTokenId" in example
    has_text = "targetText" in example
    if has_id == has_text:
        raise _fail("INVALID_REQUEST", "Each evaluation example must include exactly one of targetTokenId or targetText.")
    if has_id:
        token_id = example["targetTokenId"]
        if type(token_id) is not int or token_id < 0 or token_id >= vocab_size:
            raise _fail("INVALID_REQUEST", "targetTokenId must be a valid model vocabulary index.")
        return token_id, tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
    target_text = example["targetText"]
    if not isinstance(target_text, str) or target_text == "":
        raise _fail("INVALID_REQUEST", "targetText must be a non-empty string.")
    encoded = tokenizer.encode(target_text, add_special_tokens=False)
    if len(encoded) != 1:
        raise _fail("INVALID_REQUEST", "targetText must encode to exactly one token; leading and trailing whitespace are preserved.", encodedTokenCount=len(encoded))
    return int(encoded[0]), target_text


def _tokenize_example(tokenizer: Any, text: str, budget: dict[str, int], model: Any) -> dict[str, Any]:
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise _fail("INVALID_REQUEST", "Each inputText must tokenize to at least one input token.")
    if input_ids.shape[1] > budget["maxContextTokens"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Input exceeds the configured context token limit.", actualTokens=int(input_ids.shape[1]), maxContextTokens=budget["maxContextTokens"])
    model_max = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", None))
    if isinstance(model_max, int) and input_ids.shape[1] > model_max:
        raise _fail("INVALID_REQUEST", "Input exceeds the model context length.", actualTokens=int(input_ids.shape[1]), modelContextLength=model_max)
    return encoded


def _evaluate_example(
    model: Any,
    tokenizer: Any,
    text: str,
    target_id: int,
    device: Any,
    torch: Any,
    encoded: dict[str, Any],
    *,
    metric: str,
    negative_token_id: int | None,
) -> dict[str, Any]:
    inputs = {key: value.to(device) for key, value in encoded.items() if isinstance(value, torch.Tensor)}
    with torch.inference_mode():
        logits = model(**inputs).logits[:, -1, :]
        float_logits = logits.float()
        if not torch.isfinite(float_logits).all().item():
            raise _fail("INTERNAL_ERROR", "Model produced non-finite next-token logits.")
        log_probabilities = torch.nn.functional.log_softmax(float_logits, dim=-1)
        probabilities = torch.exp(log_probabilities)
        target_probability = float(probabilities[0, target_id].item())
        target_logit = float(float_logits[0, target_id].item())
        cross_entropy = float(-log_probabilities[0, target_id].item())
        top_id = int(torch.argmax(logits[0]).item())
        row = {
            "inputText": text,
            "targetTokenId": target_id,
            "targetTokenText": tokenizer.decode([target_id], clean_up_tokenization_spaces=False),
            "probability": target_probability,
            "topTokenId": top_id,
            "topTokenText": tokenizer.decode([top_id], clean_up_tokenization_spaces=False),
            "targetLogit": target_logit,
            "crossEntropy": cross_entropy,
        }
        if metric == "logit-difference":
            if negative_token_id is None:
                raise _fail("INVALID_REQUEST", "logit-difference requires a negative token.")
            if negative_token_id == target_id:
                raise _fail("INVALID_REQUEST", "The positive and negative tokens must be different.", tokenId=target_id)
            negative_logit = float(float_logits[0, negative_token_id].item())
            row.update({
                "negativeTokenId": negative_token_id,
                "negativeLogit": negative_logit,
                "logitDifference": target_logit - negative_logit,
            })
    if not all(math.isfinite(value) for value in (target_probability, target_logit, cross_entropy)):
        raise _fail("INTERNAL_ERROR", "Model produced a non-finite evaluation measurement.")
    if metric == "logit-difference" and not math.isfinite(row["logitDifference"]):
        raise _fail("INTERNAL_ERROR", "Model produced a non-finite logit difference.")
    return row


def _metric_row_value(example: dict[str, Any], metric: str) -> float:
    if metric == "target-token-probability":
        return float(example["probability"])
    if metric == "cross-entropy":
        return float(example["crossEntropy"])
    if metric == "logit-difference":
        return float(example["logitDifference"])
    if metric == "perplexity":
        try:
            return math.exp(float(example["crossEntropy"]))
        except OverflowError as exc:
            raise _fail("INTERNAL_ERROR", "Per-example perplexity exceeds the finite numeric range.") from exc
    raise _fail("OPERATION_UNSUPPORTED", "Unsupported evaluation metric.", metric=metric)


def _aggregate(examples: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    if metric == "perplexity":
        mean_nll = math.fsum(float(item["crossEntropy"]) for item in examples) / len(examples)
        try:
            value = math.exp(mean_nll)
        except OverflowError as exc:
            raise _fail("INTERNAL_ERROR", "Perplexity exceeds the finite numeric range.") from exc
    else:
        value = math.fsum(_metric_row_value(item, metric) for item in examples) / len(examples)
    if not math.isfinite(value):
        raise _fail("INTERNAL_ERROR", "Evaluation metric produced a non-finite aggregate.", metric=metric)
    return {"metric": metric, "value": value, "examples": examples}


def run_experiment(
    spec: dict[str, Any],
    *,
    model_path: str | None = None,
    device_name: str = "cpu",
    cancel_event: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
    include_runtime_metadata: bool = False,
) -> dict[str, Any]:
    """Run a bounded local next-token experiment for an explicitly supported family."""
    started = time.monotonic()
    if not isinstance(spec, dict):
        raise _fail("INVALID_REQUEST", "Experiment specification must be an object.")
    _require_cpu_device(device_name)
    budget = _budget(spec)
    model_path = model_path or spec.get("modelPath")
    if not isinstance(model_path, str) or not model_path:
        raise _fail("INVALID_REQUEST", "modelPath is required by the native engine.")
    manifest = inspect_model(model_path, max_model_bytes=budget["maxModelBytes"])
    model_type = manifest.get("architectureDetails", {}).get("modelType", manifest.get("architecture"))
    capabilities = capabilities_for_architecture(model_type)
    family_adapter = detect_adapter({"modelType": model_type})
    if not capabilities.baseline_inference or family_adapter is None:
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Native inference is not verified for this model architecture.", architecture=manifest["architecture"])
    estimated_cpu = manifest["totalFileBytes"] * 3
    if estimated_cpu > budget["maxCpuBytes"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Estimated native model memory exceeds maxCpuBytes.", estimatedCpuBytes=estimated_cpu, maxCpuBytes=budget["maxCpuBytes"])
    evaluation = spec.get("evaluation")
    if not isinstance(evaluation, dict):
        raise _fail("INVALID_REQUEST", "evaluation must be an object.")
    metric = evaluation.get("metric")
    if metric not in {"target-token-probability", "logit-difference", "cross-entropy", "perplexity"}:
        raise _fail("OPERATION_UNSUPPORTED", "The native backend does not support the requested evaluation metric.", metric=metric)
    has_negative_id = "negativeTokenId" in evaluation
    has_negative_text = "negativeTokenText" in evaluation
    if metric == "logit-difference":
        if has_negative_id == has_negative_text:
            raise _fail("INVALID_REQUEST", "logit-difference requires exactly one of negativeTokenId or negativeTokenText.")
    elif has_negative_id or has_negative_text:
        raise _fail("INVALID_REQUEST", "negativeTokenId and negativeTokenText are only valid for logit-difference.")
    examples = evaluation.get("examples")
    if not isinstance(examples, list) or not examples or len(examples) > budget["maxEvaluationExamples"]:
        raise _fail("INVALID_REQUEST", "evaluation.examples must be a non-empty list within maxEvaluationExamples.")
    interventions = spec.get("interventions")
    if not isinstance(interventions, list) or len(interventions) != 1:
        raise _fail("INVALID_REQUEST", "A native experiment requires exactly one intervention for interpretable comparison.")
    if not isinstance(interventions[0], dict):
        raise _fail("INVALID_REQUEST", "The single intervention must be an object.")
    intervention = interventions[0]
    intervention_kind = intervention.get("kind")
    if intervention_kind not in capabilities.interventions:
        raise _fail(
            "OPERATION_UNSUPPORTED",
            "The requested intervention is not verified for this model architecture.",
            architecture=manifest["architecture"],
            kind=intervention_kind,
        )
    captures = spec.get("captures", [])
    if not isinstance(captures, list) or len(captures) > min(16, budget["maxCandidateComponents"]):
        raise _fail("INVALID_REQUEST", "captures must be a list of at most 16 selected locations.")
    if captures and not capabilities.activation_capture:
        raise _fail("OPERATION_UNSUPPORTED", "Activation capture is not verified for this model architecture.", architecture=manifest["architecture"])
    for capture in captures:
        if not isinstance(capture, dict) or type(capture.get("layer")) is not int or capture.get("layer", -1) < 0 or capture.get("component") not in ("attn", "mlp"):
            raise _fail("INVALID_REQUEST", "Each capture requires a non-negative layer and attn or mlp component.")
    if budget["maxForwardPasses"] < len(examples) * 2:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Experiment requires more forward passes than maxForwardPasses permits.", requiredForwardPasses=len(examples) * 2, maxForwardPasses=budget["maxForwardPasses"])
    _check_cancel(cancel_event)
    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise _fail("BACKEND_UNAVAILABLE", "Native execution needs the `alter-engine[native]` dependencies (PyTorch, Transformers, and Safetensors).") from exc

    _check_device_memory(device_name, estimated_cpu, budget, torch)
    device = torch.device(device_name)
    _check_cancel(cancel_event)
    model_dir = str(Path(model_path).expanduser())
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        model = family_adapter.load_local(
            model_dir,
            device=device_name,
            max_model_bytes=budget["maxModelBytes"],
        )
    except Exception as exc:
        if isinstance(exc, EngineError):
            raise
        raise _fail("MODEL_INVALID", "Could not load this local model and tokenizer with remote code disabled.", familyId=family_adapter.family_id, reason=str(exc)) from exc
    model.to(device)
    model.eval()
    if getattr(model.config, "model_type", None) not in family_adapter.model_types:
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Loaded model does not match the selected family adapter.", familyId=family_adapter.family_id)
    check_limits = _make_limit_check(started, budget, cancel_event)
    check_limits()

    baseline_rows: list[dict[str, Any]] = []
    modified_rows: list[dict[str, Any]] = []
    prepared: list[tuple[dict[str, Any], int, dict[str, Any]]] = []
    total = len(examples) * 2
    forward_passes = 0

    for index, example in enumerate(examples):
        check_limits()
        if not isinstance(example, dict) or not isinstance(example.get("inputText"), str):
            raise _fail("INVALID_REQUEST", "Each evaluation example requires a string inputText.", exampleIndex=index)
        target_id, _ = _resolve_target(example, tokenizer, model.config.vocab_size)
        encoded = _tokenize_example(tokenizer, example["inputText"], budget, model)
        prepared.append((example, target_id, encoded))

    negative_token_id = None
    if metric == "logit-difference":
        negative_spec = {"targetTokenId": evaluation["negativeTokenId"]} if has_negative_id else {"targetText": evaluation["negativeTokenText"]}
        negative_token_id, _ = _resolve_target(negative_spec, tokenizer, model.config.vocab_size)

    baseline_capture_store = {index: [] for index in range(len(captures))}
    baseline_capture_handles = _install_captures(model, captures, baseline_capture_store, torch) if captures else []
    try:
        for index, (example, target_id, encoded) in enumerate(prepared):
            check_limits()
            row = _evaluate_example(
                model, tokenizer, example["inputText"], target_id, device, torch, encoded,
                metric=metric, negative_token_id=negative_token_id,
            )
            baseline_rows.append(row)
            forward_passes += 1
            if progress:
                progress(forward_passes, total)
            check_limits()
    finally:
        for handle in baseline_capture_handles:
            handle.remove()

    modified_capture_store = {index: [] for index in range(len(captures))}
    intervention_handles = []
    modified_capture_handles = []
    try:
        intervention_handles = _install_intervention(model, intervention, torch, family_adapter)
        modified_capture_handles = _install_captures(model, captures, modified_capture_store, torch) if captures else []
        for index, (example, target_id, encoded) in enumerate(prepared):
            check_limits()
            row = _evaluate_example(
                model, tokenizer, example["inputText"], target_id, device, torch, encoded,
                metric=metric, negative_token_id=negative_token_id,
            )
            modified_rows.append(row)
            forward_passes += 1
            if progress:
                progress(forward_passes, total)
            check_limits()
    finally:
        for handle in modified_capture_handles + intervention_handles:
            handle.remove()

    baseline = _aggregate(baseline_rows, metric)
    modified = _aggregate(modified_rows, metric)
    delta = modified["value"] - baseline["value"]
    warnings = []
    metrics = {
        "baselineMean": baseline["value"],
        "modifiedMean": modified["value"],
        "deltaMean": delta,
        "meanAbsoluteDelta": math.fsum(
            abs(_metric_row_value(changed, metric) - _metric_row_value(base, metric))
            for base, changed in zip(baseline_rows, modified_rows)
        ) / len(baseline_rows),
        "meanProbabilityDelta": math.fsum(
            changed["probability"] - base["probability"]
            for base, changed in zip(baseline_rows, modified_rows)
        ) / len(baseline_rows),
        "meanAbsoluteProbabilityDelta": math.fsum(
            abs(changed["probability"] - base["probability"])
            for base, changed in zip(baseline_rows, modified_rows)
        ) / len(baseline_rows),
    }
    if abs(baseline["value"]) > 1e-12:
        metrics["relativeChange"] = delta / abs(baseline["value"])
    else:
        warnings.append("relativeChange was omitted because the baseline metric magnitude is at or below 1e-12.")
    elapsed_ms = round((time.monotonic() - started) * 1000, 3)
    metric_labels = {
        "target-token-probability": "Target-token probability",
        "logit-difference": "Positive-minus-negative target-token logit difference",
        "cross-entropy": "Mean next-token cross-entropy",
        "perplexity": "Token-level perplexity over one-token evaluation targets",
    }
    limitations = [
        "The measured metric describes behavior only for the supplied evaluation examples; it does not establish a broad capability or a complete mechanism.",
        "The native backend executes only explicitly registered local Transformers families and does not execute model-supplied code.",
        "maxOperationMs is checked between native operations; it cannot interrupt a Transformers model or tokenizer load already in progress.",
    ]
    if capabilities.architecture == "llama":
        limitations.append("The Llama path is verified with deterministic tiny local Transformers fixtures only; pretrained-checkpoint parity and model-quality improvements are unverified.")
    if metric == "perplexity":
        limitations.append("Perplexity is exp(mean next-token negative log-likelihood) over the supplied one-token target examples; this is not full-sequence or corpus perplexity.")
    result = {
        "schemaVersion": str(spec.get("schemaVersion", "1.0")),
        "experimentId": spec.get("experimentId") or str(uuid.uuid4()),
        "status": "completed",
        "baseline": baseline,
        "modified": modified,
        "metrics": metrics,
        "evidence": f"{metric_labels[metric]} measured on identical tokenized inputs before and during the intervention.",
        "warnings": warnings,
        "limitations": limitations,
        "elapsedMs": elapsed_ms,
    }
    if include_runtime_metadata:
        result["runtime"] = _model_runtime(model)
    if captures:
        result["captures"] = [
            {
                "layer": capture["layer"],
                "component": capture["component"],
                "baseline": baseline_capture_store[index],
                "modified": modified_capture_store[index],
            }
            for index, capture in enumerate(captures)
        ]
    check_limits()
    result["elapsedMs"] = round((time.monotonic() - started) * 1000, 3)
    return result


def run_activation_patch(
    spec: dict[str, Any],
    *,
    model_path: str | None = None,
    device_name: str = "cpu",
    cancel_event: threading.Event | None = None,
    include_runtime_metadata: bool = False,
) -> dict[str, Any]:
    """Patch one explicitly aligned GPT-2 activation and measure the result.

    The reference activation is captured from a separate prompt, then inserted
    at explicit destination positions in the comparison prompt. No implicit
    token alignment or model-file mutation is performed.
    """
    started = time.monotonic()
    if not isinstance(spec, dict):
        raise _fail("INVALID_REQUEST", "Activation patch specification must be an object.")
    _require_cpu_device(device_name)
    budget = _budget(spec)
    check_limits = _make_limit_check(started, budget, cancel_event)
    check_limits()
    if budget["maxForwardPasses"] < 3:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Activation patching requires three forward passes.", requiredForwardPasses=3, maxForwardPasses=budget["maxForwardPasses"])
    model_path = model_path or spec.get("modelPath")
    if not isinstance(model_path, str) or not model_path:
        raise _fail("INVALID_REQUEST", "modelPath is required by the native engine.")
    manifest = inspect_model(model_path, max_model_bytes=budget["maxModelBytes"])
    check_limits()
    if manifest.get("architecture") != "gpt2":
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Activation patching currently supports GPT-2 compatible models only.", architecture=manifest["architecture"])
    estimated_cpu = manifest["totalFileBytes"] * 3
    if estimated_cpu > budget["maxCpuBytes"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Estimated native model memory exceeds maxCpuBytes.", estimatedCpuBytes=estimated_cpu, maxCpuBytes=budget["maxCpuBytes"])
    reference = spec.get("reference")
    comparison = spec.get("comparison")
    evaluation = spec.get("evaluation")
    patch = spec.get("patch")
    if not isinstance(reference, dict) or not isinstance(reference.get("inputText"), str) or not reference["inputText"]:
        raise _fail("INVALID_REQUEST", "reference.inputText is required.")
    if not isinstance(comparison, dict) or not isinstance(comparison.get("inputText"), str) or not comparison["inputText"]:
        raise _fail("INVALID_REQUEST", "comparison.inputText is required.")
    if not isinstance(evaluation, dict):
        raise _fail("INVALID_REQUEST", "evaluation must be an object.")
    metric = evaluation.get("metric", "target-token-probability")
    if metric not in {"target-token-probability", "logit-difference", "cross-entropy", "perplexity"}:
        raise _fail("OPERATION_UNSUPPORTED", "The native backend does not support the requested evaluation metric.", metric=metric)
    target_spec = {key: evaluation[key] for key in ("targetTokenId", "targetText") if key in evaluation}
    if len(target_spec) != 1:
        raise _fail("INVALID_REQUEST", "Activation patch evaluation requires exactly one targetTokenId or targetText.")
    has_negative_id = "negativeTokenId" in evaluation
    has_negative_text = "negativeTokenText" in evaluation
    if metric == "logit-difference" and has_negative_id == has_negative_text:
        raise _fail("INVALID_REQUEST", "logit-difference requires exactly one of negativeTokenId or negativeTokenText.")
    if metric != "logit-difference" and (has_negative_id or has_negative_text):
        raise _fail("INVALID_REQUEST", "negative token fields are only valid for logit-difference.")
    if not isinstance(patch, dict):
        raise _fail("INVALID_REQUEST", "patch must be an object with layer, location, sourcePositions, and destinationPositions.")
    patch_spec = {
        "layer": patch.get("layer"),
        "location": patch.get("location"),
        "sourcePositions": patch.get("sourcePositions"),
        "destinationPositions": patch.get("destinationPositions"),
    }
    from .interpretability import coerce_patch_spec
    coerce_patch_spec(patch_spec)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise _fail("BACKEND_UNAVAILABLE", "Native execution needs the `alter-engine[native]` dependencies (PyTorch, Transformers, and Safetensors).") from exc
    check_limits()
    _check_device_memory(device_name, estimated_cpu, budget, torch)
    device = torch.device(device_name)
    model_dir = str(Path(model_path).expanduser())
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        check_limits()
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation="eager")
    except Exception as exc:
        check_limits()
        raise _fail("MODEL_INVALID", "Could not load this local GPT-2 model and tokenizer with remote code disabled.", reason=str(exc)) from exc
    check_limits()
    model.to(device)
    model.eval()
    check_limits()
    target_id, _ = _resolve_target(target_spec, tokenizer, model.config.vocab_size)
    check_limits()
    negative_id = None
    if metric == "logit-difference":
        negative_spec = {"targetTokenId": evaluation["negativeTokenId"]} if has_negative_id else {"targetText": evaluation["negativeTokenText"]}
        negative_id, _ = _resolve_target(negative_spec, tokenizer, model.config.vocab_size)
        check_limits()
    reference_encoded = _tokenize_example(tokenizer, reference["inputText"], budget, model)
    check_limits()
    comparison_encoded = _tokenize_example(tokenizer, comparison["inputText"], budget, model)
    check_limits()
    capture_spec = {
        "layer": patch_spec["layer"],
        "location": patch_spec["location"],
        "tokenPositions": patch_spec["sourcePositions"],
    }
    capture_element_limit = min(1_000_000, max(1, budget["maxCpuBytes"] // 4))
    check_limits()
    with ActivationCaptureSession(model, [capture_spec], torch, max_elements=capture_element_limit, max_sequence_tokens=budget["maxContextTokens"]) as capture:
        reference_row = _evaluate_example(model, tokenizer, reference["inputText"], target_id, device, torch, reference_encoded, metric=metric, negative_token_id=negative_id)
        check_limits()
    if not capture.values[0]:
        raise _fail("INTERNAL_ERROR", "Reference activation capture produced no value.")
    reference_activation = capture.values[0][0]
    check_limits()
    comparison_row = _evaluate_example(model, tokenizer, comparison["inputText"], target_id, device, torch, comparison_encoded, metric=metric, negative_token_id=negative_id)
    check_limits()
    # Capture already selected the source positions to avoid retaining a full
    # sequence. The patch session therefore indexes the compact [0..N) view.
    compact_patch_spec = patch_spec | {"sourcePositions": list(range(len(patch_spec["sourcePositions"])))}
    with ActivationPatchSession(model, compact_patch_spec, reference_activation, torch, max_elements=capture_element_limit):
        patched_row = _evaluate_example(model, tokenizer, comparison["inputText"], target_id, device, torch, comparison_encoded, metric=metric, negative_token_id=negative_id)
        check_limits()
    reference_value = _metric_row_value(reference_row, metric)
    comparison_value = _metric_row_value(comparison_row, metric)
    patched_value = _metric_row_value(patched_row, metric)
    denominator = reference_value - comparison_value
    metrics: dict[str, float] = {
        "referenceValue": reference_value,
        "comparisonValue": comparison_value,
        "patchedValue": patched_value,
        "patchedChangeFromComparison": patched_value - comparison_value,
    }
    warnings: list[str] = []
    if abs(denominator) > 1e-12:
        metrics["normalizedRecovery"] = (patched_value - comparison_value) / denominator
    else:
        warnings.append("normalizedRecovery was omitted because the reference/comparison metric difference is at or below 1e-12.")
    check_limits()
    elapsed_ms = round((time.monotonic() - started) * 1000, 3)
    result = {
        "schemaVersion": str(spec.get("schemaVersion", "1.0")),
        "operation": "activation-patching",
        "experimentId": spec.get("experimentId") or str(uuid.uuid4()),
        "status": "completed",
        "modelId": spec.get("modelId") or manifest["modelId"],
        "metric": metric,
        "reference": reference_row,
        "comparison": comparison_row,
        "patched": patched_row,
        "patch": patch_spec,
        "metrics": metrics,
        "warnings": warnings,
        "limitations": [
            "Patching replaces one explicitly aligned activation location and token mapping; it does not prove a complete mechanism.",
            "Reference and comparison prompts are evaluated on one target metric and must be interpreted with their tokenization and positional alignment.",
            "The native activation patching path currently supports GPT-2-compatible models only.",
        ],
        "elapsedMs": elapsed_ms,
    }
    if include_runtime_metadata:
        result["runtime"] = _model_runtime(model)
    check_limits()
    result["elapsedMs"] = round((time.monotonic() - started) * 1000, 3)
    return result


def _make_limit_check(started: float, budget: dict[str, int], cancel_event: threading.Event | None) -> Callable[[], None]:
    def check() -> None:
        _check_cancel(cancel_event)
        elapsed_ms = (time.monotonic() - started) * 1000
        if elapsed_ms > budget["maxOperationMs"]:
            raise _fail("EXPERIMENT_TIMEOUT", "Experiment exceeded maxOperationMs.", elapsedMs=round(elapsed_ms), maxOperationMs=budget["maxOperationMs"])
    return check


def run_autonomous_optimization(
    request: dict[str, Any],
    *,
    model_path: str,
    device_name: str = "cpu",
    cancel_event: threading.Event | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run the bounded GPT-2 development search and single held-out gate."""
    from .optimizer import run_autonomous_optimization as optimize

    return optimize(request, model_path=model_path, device_name=device_name, cancel_event=cancel_event, progress=progress)


def create_artifact(
    spec: dict[str, Any],
    result: dict[str, Any],
    *,
    model_path: str | None = None,
    alter_version: str = "0.1.0",
) -> dict[str, Any]:
    model_path = model_path or spec.get("modelPath")
    if not model_path:
        raise _fail("INVALID_REQUEST", "A model path is required to create an artifact.")
    manifest = inspect_model(model_path, max_model_bytes=(spec.get("resourceBudget") or {}).get("maxModelBytes", DEFAULT_BUDGET["maxModelBytes"]))
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    elapsed = float(result.get("elapsedMs", 0))
    return {
        "schemaVersion": result.get("schemaVersion", "1.0"),
        "alterVersion": alter_version,
        "artifactId": f"{result.get('experimentId', uuid.uuid4())}.alter",
        "createdAt": now,
        "completedAt": now,
        "model": {
            "modelId": spec.get("modelId") or manifest["modelId"],
            "architecture": manifest["architecture"],
            **({"fingerprint": manifest["fingerprint"]} if manifest.get("fingerprint") else {}),
        },
        "backend": spec.get("backend", "pytorch-cpu"),
        "evaluation": spec.get("evaluation"),
        "interventions": spec.get("interventions"),
        "resourceBudget": spec.get("resourceBudget") or DEFAULT_BUDGET,
        "result": result,
        "resourceUsage": {"elapsedMs": elapsed, "forwardPasses": len((spec.get("evaluation") or {}).get("examples", [])) * 2},
        "warnings": result.get("warnings", []),
        "limitations": result.get("limitations", []),
    }


def scan_components(
    request: dict[str, Any],
    *,
    model_path: str,
    device_name: str = "cpu",
    cancel_event: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run a bounded, one-at-a-time ablation scan over explicit candidates."""
    started = time.monotonic()
    if not isinstance(request, dict):
        raise _fail("INVALID_REQUEST", "Component scan request must be an object.")
    _require_cpu_device(device_name)
    budget = _budget(request)
    model_path = model_path or request.get("modelPath")
    if not isinstance(model_path, str) or not model_path:
        raise _fail("INVALID_REQUEST", "modelPath is required by the native engine.")
    manifest = inspect_model(model_path, max_model_bytes=budget["maxModelBytes"])
    model_type = manifest.get("architectureDetails", {}).get("modelType", manifest.get("architecture"))
    capabilities = capabilities_for_architecture(model_type)
    if not capabilities.component_scan:
        raise _fail("OPERATION_UNSUPPORTED", "Component importance scans are not verified for this model architecture.", architecture=manifest["architecture"])
    candidates = request.get("candidates")
    evaluation = request.get("evaluation")
    if not isinstance(candidates, list) or not candidates:
        raise _fail("INVALID_REQUEST", "A component scan needs a non-empty candidates list.")
    if len(candidates) > budget["maxCandidateComponents"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Candidate count exceeds maxCandidateComponents.", candidateCount=len(candidates), maxCandidateComponents=budget["maxCandidateComponents"])
    if not isinstance(evaluation, dict) or not isinstance(evaluation.get("examples"), list) or not evaluation["examples"]:
        raise _fail("INVALID_REQUEST", "A component scan needs a non-empty evaluation.examples list.")
    if len(evaluation["examples"]) > budget["maxEvaluationExamples"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Evaluation examples exceed maxEvaluationExamples.")
    total_forward_passes = len(candidates) * len(evaluation["examples"]) * 2
    if total_forward_passes > budget["maxForwardPasses"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Component scan requires more forward passes than maxForwardPasses permits.", requiredForwardPasses=total_forward_passes, maxForwardPasses=budget["maxForwardPasses"])

    check_limits = _make_limit_check(started, budget, cancel_event)
    ranked: list[dict[str, Any]] = []
    baseline_value: float | None = None
    completed_passes = 0
    warnings: list[str] = []
    for index, candidate in enumerate(candidates):
        check_limits()
        elapsed = (time.monotonic() - started) * 1000
        remaining_ms = budget["maxOperationMs"] - int(elapsed)
        if remaining_ms <= 0:
            raise _fail("EXPERIMENT_TIMEOUT", "Component scan exceeded maxOperationMs.", elapsedMs=round(elapsed), maxOperationMs=budget["maxOperationMs"])
        experiment_spec = {
            "schemaVersion": request.get("schemaVersion", "1.0"),
            "experimentId": f"{request.get('experimentId', 'scan')}:{index}",
            "modelId": request.get("modelId", ""),
            "backend": request.get("backend", "pytorch-cpu"),
            "evaluation": evaluation,
            "interventions": [candidate],
            "resourceBudget": budget | {"maxOperationMs": remaining_ms},
        }

        def report_progress(done: int, _total: int, completed_before_candidate: int = completed_passes) -> None:
            if progress:
                progress(completed_before_candidate + done, total_forward_passes)

        result = run_experiment(
            experiment_spec,
            model_path=model_path,
            device_name=device_name,
            cancel_event=cancel_event,
            progress=report_progress,
        )
        check_limits()
        completed_passes += len(evaluation["examples"]) * 2
        current_baseline = result["baseline"]["value"]
        if baseline_value is None:
            baseline_value = current_baseline
        elif not math.isclose(current_baseline, baseline_value, rel_tol=1e-6, abs_tol=1e-8):
            warnings.append("Baseline objective varied between candidate runs.")
        modified_value = result["modified"]["value"]
        change = modified_value - current_baseline
        ranked.append({
            "candidateId": _candidate_id(candidate),
            "intervention": candidate,
            "baselineMetric": current_baseline,
            "modifiedMetric": modified_value,
            "absoluteChange": change,
            "relativeChange": change / abs(current_baseline) if abs(current_baseline) > 1e-12 else None,
            "numberOfExamples": len(evaluation["examples"]),
            "executionTimeMs": result["elapsedMs"],
            "metrics": result["metrics"],
        })
    ranked.sort(key=lambda item: abs(item["absoluteChange"]), reverse=True)
    result = {
        "schemaVersion": "1.0",
        "modelId": request.get("modelId", ""),
        "metric": evaluation.get("metric"),
        "status": "completed",
        "baselineMetric": baseline_value,
        "candidateCount": len(ranked),
        "forwardPasses": total_forward_passes,
        "rankedCandidates": ranked,
        "warnings": warnings,
        "limitations": [
            "This bounded ablation-based importance scan measures effects on the supplied examples; it is not a complete circuit-discovery method.",
            "Each candidate is run as a separate experiment; model weights are reloaded for every candidate, so scan time scales with candidate count.",
        ],
        "elapsedMs": round((time.monotonic() - started) * 1000, 3),
    }
    check_limits()
    result["elapsedMs"] = round((time.monotonic() - started) * 1000, 3)
    return result


def run_dataset_experiment(
    request: dict[str, Any],
    *,
    model_path: str,
    device_name: str = "cpu",
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run one bounded intervention independently for every JSONL example.

    A failed example is retained in ``failedExamples`` rather than silently
    dropped. Each row is isolated in its own native run so a tokenizer or
    target-token error cannot contaminate the remaining measurements.
    """
    started = time.monotonic()
    if not isinstance(request, dict):
        raise _fail("INVALID_REQUEST", "Dataset experiment request must be an object.")
    _require_cpu_device(device_name)
    budget = _budget(request)
    check_limits = _make_limit_check(started, budget, cancel_event)
    check_limits()
    dataset = request.get("dataset")
    evaluation_config = request.get("evaluation")
    intervention = request.get("intervention")
    if not isinstance(dataset, list) or not dataset:
        raise _fail("INVALID_REQUEST", "Dataset experiment requires a non-empty dataset array.")
    if len(dataset) > budget["maxEvaluationExamples"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Dataset exceeds maxEvaluationExamples.", exampleCount=len(dataset), maxEvaluationExamples=budget["maxEvaluationExamples"])
    if not isinstance(evaluation_config, dict) or evaluation_config.get("metric") not in {"target-token-probability", "logit-difference", "cross-entropy", "perplexity"}:
        raise _fail("INVALID_REQUEST", "Dataset evaluation requires a supported metric.")
    if not isinstance(intervention, dict):
        raise _fail("INVALID_REQUEST", "Dataset experiment requires one intervention object.")
    metric = evaluation_config["metric"]
    bootstrap_samples = evaluation_config.get("bootstrapSamples", 0)
    seed = evaluation_config.get("seed", 0)
    if type(bootstrap_samples) is not int or bootstrap_samples < 0 or bootstrap_samples > 10_000:
        raise _fail("INVALID_REQUEST", "bootstrapSamples must be an integer between 0 and 10000.")
    if type(seed) is not int or not -MAX_SAFE_INTEGER <= seed <= MAX_SAFE_INTEGER:
        raise _fail("INVALID_REQUEST", "seed must be a safe integer between -9007199254740991 and 9007199254740991.")
    if budget["maxForwardPasses"] < len(dataset) * 2:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Dataset experiment exceeds maxForwardPasses.", requiredForwardPasses=len(dataset) * 2, maxForwardPasses=budget["maxForwardPasses"])
    row_ids: list[str] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(dataset):
        if isinstance(row, dict) and "id" in row:
            row_id = row["id"]
            if not isinstance(row_id, str) or not row_id.strip():
                raise _fail("INVALID_REQUEST", "Dataset row id must be a non-empty string when provided.", exampleIndex=index)
        else:
            row_id = str(index)
        if row_id in seen_ids:
            raise _fail("INVALID_REQUEST", "Dataset row ids must be unique.", exampleId=row_id)
        seen_ids.add(row_id)
        row_ids.append(row_id)
    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for index, row in enumerate(dataset):
        check_limits()
        row_id = row_ids[index]
        try:
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"]:
                raise _fail("INVALID_REQUEST", "Each dataset row requires a non-empty prompt.", exampleId=str(row_id))
            target = row.get("target", row.get("targetText"))
            if not isinstance(target, str) or not target:
                raise _fail("INVALID_REQUEST", "Each dataset row requires a non-empty target.", exampleId=str(row_id))
            negative = row.get("alternative", row.get("negativeTokenText", evaluation_config.get("negativeTokenText")))
            if metric == "logit-difference" and (not isinstance(negative, str) or not negative):
                raise _fail("INVALID_REQUEST", "Each logit-difference row requires an alternative token.", exampleId=str(row_id))
            if "metadata" in row and not isinstance(row["metadata"], dict):
                raise _fail("INVALID_REQUEST", "Dataset metadata must be an object when provided.", exampleId=row_id)
            evaluation = {"metric": metric, "examples": [{"inputText": row["prompt"], "targetText": target}]}
            if metric == "logit-difference":
                evaluation["negativeTokenText"] = negative
            child_spec = {
                "schemaVersion": request.get("schemaVersion", "1.0"),
                "experimentId": f"{request.get('experimentId', 'dataset')}:{row_id}",
                "modelId": request.get("modelId", ""),
                "backend": request.get("backend", "pytorch-cpu"),
                "evaluation": evaluation,
                "interventions": [intervention],
                "resourceBudget": budget | {
                    "maxForwardPasses": 2,
                    "maxOperationMs": max(1, budget["maxOperationMs"] - int((time.monotonic() - started) * 1000)),
                },
            }
            result = run_experiment(child_spec, model_path=model_path, device_name=device_name, cancel_event=cancel_event)
            check_limits()
            baseline_value = float(result["baseline"]["value"])
            modified_value = float(result["modified"]["value"])
            completed.append({
                "id": str(row_id),
                "baseline": baseline_value,
                "modified": modified_value,
                "delta": modified_value - baseline_value,
                "executionTimeMs": result.get("elapsedMs", 0),
                "metric": metric,
                **({"metadata": row["metadata"]} if "metadata" in row else {}),
            })
        except EngineError as exc:
            if exc.code in {"EXPERIMENT_CANCELLED", "EXPERIMENT_TIMEOUT"}:
                raise
            failed.append({"id": str(row_id), "code": exc.code, "message": exc.message})
    if not completed:
        status = "failed"
    elif failed:
        status = "partial"
    else:
        status = "completed"
    baseline_values = [item["baseline"] for item in completed]
    modified_values = [item["modified"] for item in completed]
    deltas = [item["delta"] for item in completed]
    aggregate: dict[str, Any] = {
        "baselineMean": statistics.fmean(baseline_values) if baseline_values else None,
        "modifiedMean": statistics.fmean(modified_values) if modified_values else None,
        "deltaMean": statistics.fmean(deltas) if deltas else None,
        "baselineMedian": statistics.median(baseline_values) if baseline_values else None,
        "modifiedMedian": statistics.median(modified_values) if modified_values else None,
        "deltaMedian": statistics.median(deltas) if deltas else None,
        "deltaPopulationStdDev": statistics.pstdev(deltas) if len(deltas) > 1 else 0.0 if deltas else None,
        "meanAbsoluteDelta": statistics.fmean(abs(value) for value in deltas) if deltas else None,
    }
    if bootstrap_samples and deltas:
        rng = random.Random(seed)
        means = sorted(statistics.fmean(rng.choice(deltas) for _ in deltas) for _ in range(bootstrap_samples))
        aggregate["bootstrap95Ci"] = {
            "samples": bootstrap_samples,
            "seed": seed,
            "lower": means[max(0, int(0.025 * bootstrap_samples) - 1)],
            "upper": means[min(len(means) - 1, int(0.975 * bootstrap_samples))],
        }
    check_limits()
    result = {
        "schemaVersion": str(request.get("schemaVersion", "1.0")),
        "operation": "dataset-experiment",
        "experimentId": request.get("experimentId") or str(uuid.uuid4()),
        "status": status,
        "modelId": request.get("modelId", ""),
        "metric": metric,
        "intervention": intervention,
        "exampleCount": len(dataset),
        "completedCount": len(completed),
        "failedCount": len(failed),
        "examples": completed,
        "failedExamples": failed,
        "aggregate": aggregate,
        "warnings": (["Some dataset examples failed and were retained in failedExamples."] if failed else []),
        "limitations": [
            "Each example is an independent bounded experiment; aggregate effects are conditional on this dataset.",
            "Failed examples are never silently dropped, but aggregate values use completed examples only.",
            "Bootstrap intervals are deterministic exploratory summaries, not population confidence guarantees.",
        ],
        "elapsedMs": round((time.monotonic() - started) * 1000, 3),
    }
    check_limits()
    result["elapsedMs"] = round((time.monotonic() - started) * 1000, 3)
    check_limits()
    return result


def _candidate_id(candidate: Any) -> str:
    if not isinstance(candidate, dict):
        return "invalid-candidate"
    fields = [candidate.get("kind", "unknown")]
    for key in ("layer", "component", "head", "neuron"):
        if key in candidate:
            fields.append(f"{key}={candidate[key]}")
    return "/".join(fields)


def validate_artifact(artifact: Any) -> None:
    max_safe_integer = (1 << 53) - 1

    def invalid(path: str, reason: str) -> None:
        raise _fail("INVALID_REQUEST", f"Invalid experiment artifact at {path}: {reason}.")

    def object_at(value: Any, path: str, required: set[str], optional: set[str] | None = None) -> dict[str, Any]:
        if not isinstance(value, dict):
            invalid(path, "must be an object")
        allowed = required | (optional or set())
        extra = [key for key in value if not isinstance(key, str) or key not in allowed]
        missing = required - value.keys()
        if extra:
            invalid(path, f"contains unsupported properties {sorted(map(str, extra))[:5]}")
        if missing:
            invalid(path, f"is missing required properties {sorted(missing)}")
        return value

    def string_at(value: Any, path: str, *, allow_empty: bool = False) -> str:
        if not isinstance(value, str) or (not allow_empty and not value.strip()):
            invalid(path, "must be a non-empty string")
        return value

    def integer_at(value: Any, path: str, *, minimum: int = 0) -> int:
        if type(value) is not int or value < minimum or value > max_safe_integer:
            invalid(path, f"must be a safe integer >= {minimum}")
        return value

    def finite_at(value: Any, path: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            invalid(path, "must be a finite number")
        try:
            finite = math.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite or minimum is not None and value < minimum or maximum is not None and value > maximum:
            invalid(path, "is outside its finite numeric bounds")
        return float(value)

    def string_array_at(value: Any, path: str) -> list[str]:
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            invalid(path, "must be an array of strings")
        return value

    def datetime_at(value: Any, path: str) -> datetime:
        text = string_at(value, path)
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            invalid(path, "must be an ISO date-time")
        if "T" not in text and "t" not in text or parsed.tzinfo is None or parsed.utcoffset() is None:
            invalid(path, "must include a date, time, and timezone")
        return parsed

    def close_enough(actual: float, expected: float) -> bool:
        return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8)

    def validate_budget(value: Any, path: str) -> None:
        keys = {
            "maxModelBytes", "maxCpuBytes", "maxGpuBytes", "maxContextTokens", "maxBatchSize",
            "maxCandidateComponents", "maxEvaluationExamples", "maxForwardPasses", "maxOperationMs",
            "maxConcurrentExperiments",
        }
        budget = object_at(value, path, keys)
        for key in keys:
            integer_at(budget[key], f"{path}.{key}", minimum=0 if key == "maxGpuBytes" else 1)

    def validate_evaluation(value: Any, path: str) -> list[dict[str, Any]]:
        evaluation = object_at(value, path, {"metric", "examples"}, {"seed", "negativeTokenId", "negativeTokenText"})
        if evaluation["metric"] not in {"target-token-probability", "logit-difference", "cross-entropy", "perplexity"}:
            invalid(f"{path}.metric", "is not a supported evaluation metric")
        has_negative_id = "negativeTokenId" in evaluation
        has_negative_text = "negativeTokenText" in evaluation
        if evaluation["metric"] == "logit-difference":
            if has_negative_id == has_negative_text:
                invalid(path, "logit-difference requires exactly one negative token reference")
            if has_negative_id:
                integer_at(evaluation["negativeTokenId"], f"{path}.negativeTokenId")
            else:
                string_at(evaluation["negativeTokenText"], f"{path}.negativeTokenText")
        elif has_negative_id or has_negative_text:
            invalid(path, "negative token fields are only valid for logit-difference")
        examples = evaluation["examples"]
        if not isinstance(examples, list) or not examples:
            invalid(f"{path}.examples", "must contain at least one example")
        for index, raw_example in enumerate(examples):
            example_path = f"{path}.examples[{index}]"
            example = object_at(raw_example, example_path, {"inputText"}, {"targetTokenId", "targetText"})
            string_at(example["inputText"], f"{example_path}.inputText", allow_empty=True)
            has_id = "targetTokenId" in example
            has_text = "targetText" in example
            if has_id == has_text:
                invalid(example_path, "must provide exactly one of targetTokenId or targetText")
            if has_id:
                integer_at(example["targetTokenId"], f"{example_path}.targetTokenId")
            if has_text:
                string_at(example["targetText"], f"{example_path}.targetText")
        if "seed" in evaluation:
            integer_at(evaluation["seed"], f"{path}.seed")
        return examples

    def validate_interventions(value: Any) -> None:
        if not isinstance(value, list):
            invalid("$.interventions", "must be an array")
        required_by_kind = {
            "mlp-channel-ablation": {"kind", "layer", "neuron"},
            "attention-head-ablation": {"kind", "layer", "head"},
            "layer-contribution-ablation": {"kind", "layer", "component"},
            "activation-scaling": {"kind", "layer", "component", "scale"},
            "weight-masking": {"kind", "tensorName", "flatIndex"},
        }
        for index, raw_intervention in enumerate(value):
            path = f"$.interventions[{index}]"
            if not isinstance(raw_intervention, dict):
                invalid(path, "must be an object")
            kind = raw_intervention.get("kind")
            if not isinstance(kind, str):
                invalid(f"{path}.kind", "is not a supported intervention")
            required = required_by_kind.get(kind)
            if required is None:
                invalid(f"{path}.kind", "is not a supported intervention")
            if kind == "weight-masking":
                optional = {"maskValue"}
            else:
                optional = {"tokenPositions"}
            intervention = object_at(raw_intervention, path, required, optional)
            if kind == "weight-masking":
                tensor_name = string_at(intervention["tensorName"], f"{path}.tensorName")
                if len(tensor_name) > 512:
                    invalid(f"{path}.tensorName", "must not exceed 512 characters")
                integer_at(intervention["flatIndex"], f"{path}.flatIndex")
                if "maskValue" in intervention:
                    finite_at(intervention["maskValue"], f"{path}.maskValue", minimum=-100, maximum=100)
                continue
            integer_at(intervention["layer"], f"{path}.layer")
            if kind == "mlp-channel-ablation":
                integer_at(intervention["neuron"], f"{path}.neuron")
            elif kind == "attention-head-ablation":
                integer_at(intervention["head"], f"{path}.head")
            else:
                if intervention["component"] not in ("attn", "mlp"):
                    invalid(f"{path}.component", "must be attn or mlp")
                if kind == "activation-scaling":
                    finite_at(intervention["scale"], f"{path}.scale", minimum=-100, maximum=100)
            if "tokenPositions" in intervention:
                positions = intervention["tokenPositions"]
                if not isinstance(positions, list):
                    invalid(f"{path}.tokenPositions", "must be an array")
                for pos_index, position in enumerate(positions):
                    integer_at(position, f"{path}.tokenPositions[{pos_index}]")

    def validate_measurement(value: Any, path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        measurement = object_at(value, path, {"metric", "value", "examples"})
        metric = measurement["metric"]
        if metric not in {"target-token-probability", "logit-difference", "cross-entropy", "perplexity"}:
            invalid(f"{path}.metric", "is not a supported evaluation metric")
        minimum = 0 if metric != "logit-difference" else None
        maximum = 1 if metric == "target-token-probability" else None
        metric_value = finite_at(measurement["value"], f"{path}.value", minimum=minimum, maximum=maximum)
        examples = measurement["examples"]
        if not isinstance(examples, list) or not examples:
            invalid(f"{path}.examples", "must contain at least one prediction")
        metric_values = []
        for index, raw_example in enumerate(examples):
            example_path = f"{path}.examples[{index}]"
            prediction = object_at(
                raw_example,
                example_path,
                {"inputText", "targetTokenId", "probability", "topTokenId"},
                {"targetTokenText", "topTokenText", "targetLogit", "negativeTokenId", "negativeTokenText", "negativeLogit", "logitDifference", "crossEntropy"},
            )
            string_at(prediction["inputText"], f"{example_path}.inputText", allow_empty=True)
            integer_at(prediction["targetTokenId"], f"{example_path}.targetTokenId")
            probability = finite_at(prediction["probability"], f"{example_path}.probability", minimum=0, maximum=1)
            integer_at(prediction["topTokenId"], f"{example_path}.topTokenId")
            for text_key in ("targetTokenText", "negativeTokenText", "topTokenText"):
                if text_key in prediction:
                    string_at(prediction[text_key], f"{example_path}.{text_key}", allow_empty=True)
            if "targetLogit" in prediction:
                finite_at(prediction["targetLogit"], f"{example_path}.targetLogit")
            cross_entropy = None
            if "crossEntropy" in prediction:
                cross_entropy = finite_at(prediction["crossEntropy"], f"{example_path}.crossEntropy", minimum=0)
            if metric in {"cross-entropy", "perplexity"} and cross_entropy is None:
                invalid(f"{example_path}.crossEntropy", "is required for this metric")
            if metric == "target-token-probability":
                metric_values.append(probability)
            elif metric == "cross-entropy":
                metric_values.append(float(cross_entropy))
            elif metric == "perplexity":
                if cross_entropy is None:
                    invalid(f"{example_path}.crossEntropy", "is required for this metric")
                try:
                    metric_values.append(math.exp(cross_entropy))
                except OverflowError:
                    invalid(f"{example_path}.crossEntropy", "exceeds the finite per-token perplexity range")
            else:
                if not {"targetLogit", "negativeTokenId", "negativeLogit", "logitDifference"}.issubset(prediction):
                    invalid(example_path, "logit-difference requires positive and negative token logits")
                negative_id = integer_at(prediction["negativeTokenId"], f"{example_path}.negativeTokenId")
                if negative_id == prediction["targetTokenId"]:
                    invalid(example_path, "positive and negative tokens must differ")
                negative_logit = finite_at(prediction["negativeLogit"], f"{example_path}.negativeLogit")
                logit_difference = finite_at(prediction["logitDifference"], f"{example_path}.logitDifference")
                target_logit = float(prediction["targetLogit"])
                if not close_enough(logit_difference, target_logit - negative_logit):
                    invalid(f"{example_path}.logitDifference", "does not equal targetLogit minus negativeLogit")
                metric_values.append(logit_difference)
        if metric == "perplexity":
            try:
                expected_mean = math.exp(math.fsum(float(item["crossEntropy"]) for item in examples) / len(examples))
            except OverflowError:
                invalid(f"{path}.value", "exceeds the finite perplexity range")
        else:
            expected_mean = math.fsum(metric_values) / len(metric_values)
        if not close_enough(metric_value, expected_mean):
            invalid(f"{path}.value", "does not equal the aggregate of the example measurements")
        return measurement, examples

    def validate_result(value: Any) -> dict[str, Any]:
        required = {"schemaVersion", "experimentId", "status", "baseline", "modified", "metrics", "evidence", "warnings", "limitations", "elapsedMs"}
        result = object_at(value, "$.result", required, {"modelId", "captures"})
        if result["schemaVersion"] != "1.0":
            invalid("$.result.schemaVersion", "must equal 1.0")
        string_at(result["experimentId"], "$.result.experimentId")
        if result["status"] != "completed":
            invalid("$.result.status", "must be completed for an artifact")
        if "modelId" in result:
            string_at(result["modelId"], "$.result.modelId")
        baseline, baseline_examples = validate_measurement(result["baseline"], "$.result.baseline")
        modified, modified_examples = validate_measurement(result["modified"], "$.result.modified")
        if baseline["metric"] != modified["metric"]:
            invalid("$.result.modified.metric", "must match the baseline metric")
        if len(baseline_examples) != len(modified_examples):
            invalid("$.result.modified.examples", "must align with baseline examples")
        for index, (base, changed) in enumerate(zip(baseline_examples, modified_examples)):
            if base["inputText"] != changed["inputText"] or base["targetTokenId"] != changed["targetTokenId"]:
                invalid(f"$.result.modified.examples[{index}]", "must use the same input and target as baseline")
            if base.get("negativeTokenId") != changed.get("negativeTokenId"):
                invalid(f"$.result.modified.examples[{index}].negativeTokenId", "must match the baseline negative token")
        metrics = result["metrics"]
        if not isinstance(metrics, dict) or any(not isinstance(key, str) for key in metrics):
            invalid("$.result.metrics", "must be an object with string keys")
        for key, metric_value in metrics.items():
            finite_at(metric_value, f"$.result.metrics.{key}")
        metric = baseline["metric"]

        def metric_row(row: dict[str, Any]) -> float:
            if metric == "target-token-probability":
                return float(row["probability"])
            if metric == "cross-entropy":
                return float(row["crossEntropy"])
            if metric == "logit-difference":
                return float(row["logitDifference"])
            try:
                return math.exp(float(row["crossEntropy"]))
            except OverflowError:
                invalid("$.result.metrics.meanAbsoluteDelta", "contains an unrepresentable per-example perplexity")

        expected_metrics = {
            "baselineMean": finite_at(baseline["value"], "$.result.baseline.value"),
            "modifiedMean": finite_at(modified["value"], "$.result.modified.value"),
            "deltaMean": float(modified["value"]) - float(baseline["value"]),
            "meanAbsoluteDelta": math.fsum(abs(metric_row(changed) - metric_row(base)) for base, changed in zip(baseline_examples, modified_examples)) / len(baseline_examples),
            "meanProbabilityDelta": math.fsum(float(changed["probability"]) - float(base["probability"]) for base, changed in zip(baseline_examples, modified_examples)) / len(baseline_examples),
            "meanAbsoluteProbabilityDelta": math.fsum(abs(float(changed["probability"]) - float(base["probability"])) for base, changed in zip(baseline_examples, modified_examples)) / len(baseline_examples),
        }
        if abs(float(baseline["value"])) > 1e-12:
            expected_metrics["relativeChange"] = (float(modified["value"]) - float(baseline["value"])) / abs(float(baseline["value"]))
        elif "relativeChange" in metrics:
            invalid("$.result.metrics.relativeChange", "must be omitted when the baseline is at or below the numerical threshold")
        for key, expected in expected_metrics.items():
            if key in metrics and not close_enough(float(metrics[key]), expected):
                invalid(f"$.result.metrics.{key}", "is inconsistent with the measured examples")
        string_at(result["evidence"], "$.result.evidence", allow_empty=True)
        string_array_at(result["warnings"], "$.result.warnings")
        string_array_at(result["limitations"], "$.result.limitations")
        finite_at(result["elapsedMs"], "$.result.elapsedMs", minimum=0)
        captures = result.get("captures")
        if captures is not None:
            if not isinstance(captures, list):
                invalid("$.result.captures", "must be an array")
            for capture_index, raw_capture in enumerate(captures):
                capture_path = f"$.result.captures[{capture_index}]"
                capture = object_at(raw_capture, capture_path, {"layer", "component", "baseline", "modified"})
                integer_at(capture["layer"], f"{capture_path}.layer")
                if capture["component"] not in ("attn", "mlp"):
                    invalid(f"{capture_path}.component", "must be attn or mlp")
                for phase in ("baseline", "modified"):
                    summaries = capture[phase]
                    phase_path = f"{capture_path}.{phase}"
                    if not isinstance(summaries, list) or not summaries:
                        invalid(phase_path, "must contain at least one activation summary")
                    for summary_index, raw_summary in enumerate(summaries):
                        summary_path = f"{phase_path}[{summary_index}]"
                        summary = object_at(raw_summary, summary_path, {"shape", "dtype", "mean", "std", "min", "max", "l2Norm"})
                        shape = summary["shape"]
                        if not isinstance(shape, list) or not shape:
                            invalid(f"{summary_path}.shape", "must contain positive dimensions")
                        for dimension_index, dimension in enumerate(shape):
                            integer_at(dimension, f"{summary_path}.shape[{dimension_index}]", minimum=1)
                        string_at(summary["dtype"], f"{summary_path}.dtype")
                        finite_at(summary["mean"], f"{summary_path}.mean")
                        finite_at(summary["std"], f"{summary_path}.std", minimum=0)
                        finite_at(summary["min"], f"{summary_path}.min")
                        finite_at(summary["max"], f"{summary_path}.max")
                        finite_at(summary["l2Norm"], f"{summary_path}.l2Norm", minimum=0)
        return result

    required = {
        "schemaVersion", "alterVersion", "artifactId", "createdAt", "completedAt", "model", "backend",
        "evaluation", "interventions", "resourceBudget", "result", "resourceUsage", "warnings", "limitations",
    }
    root = object_at(artifact, "$", required)
    if root["schemaVersion"] != "1.0":
        invalid("$.schemaVersion", "must equal 1.0")
    string_at(root["alterVersion"], "$.alterVersion")
    artifact_id = string_at(root["artifactId"], "$.artifactId")
    created_at = datetime_at(root["createdAt"], "$.createdAt")
    completed_at = datetime_at(root["completedAt"], "$.completedAt")
    if completed_at < created_at:
        invalid("$.completedAt", "must not precede createdAt")
    model = object_at(root["model"], "$.model", {"modelId", "architecture"}, {"fingerprint"})
    model_id = string_at(model["modelId"], "$.model.modelId")
    string_at(model["architecture"], "$.model.architecture")
    if "fingerprint" in model:
        string_at(model["fingerprint"], "$.model.fingerprint")
    string_at(root["backend"], "$.backend")
    evaluation = root["evaluation"]
    evaluation_examples = validate_evaluation(evaluation, "$.evaluation")
    validate_interventions(root["interventions"])
    validate_budget(root["resourceBudget"], "$.resourceBudget")
    result = validate_result(root["result"])
    if result["baseline"]["metric"] != evaluation["metric"]:
        invalid("$.result.baseline.metric", "must match evaluation.metric")
    if artifact_id != f"{result['experimentId']}.alter":
        invalid("$.artifactId", "must match result.experimentId with the .alter suffix")
    if "modelId" in result and result["modelId"] != model_id:
        invalid("$.result.modelId", "must match model.modelId")
    result_examples = result["baseline"]["examples"]
    if len(result_examples) != len(evaluation_examples):
        invalid("$.result.baseline.examples", "must align with evaluation.examples")
    for index, (prediction, example) in enumerate(zip(result_examples, evaluation_examples)):
        if prediction["inputText"] != example["inputText"]:
            invalid(f"$.result.baseline.examples[{index}].inputText", "must match evaluation.examples")
        if "targetTokenId" in example and prediction["targetTokenId"] != example["targetTokenId"]:
            invalid(f"$.result.baseline.examples[{index}].targetTokenId", "must match evaluation.examples")
        if "negativeTokenId" in evaluation and prediction.get("negativeTokenId") != evaluation["negativeTokenId"]:
            invalid(f"$.result.baseline.examples[{index}].negativeTokenId", "must match evaluation.negativeTokenId")
    usage = object_at(root["resourceUsage"], "$.resourceUsage", {"elapsedMs", "forwardPasses"}, {"peakCpuBytes", "peakGpuBytes"})
    finite_at(usage["elapsedMs"], "$.resourceUsage.elapsedMs", minimum=0)
    integer_at(usage["forwardPasses"], "$.resourceUsage.forwardPasses")
    if "peakCpuBytes" in usage:
        integer_at(usage["peakCpuBytes"], "$.resourceUsage.peakCpuBytes")
    if "peakGpuBytes" in usage:
        integer_at(usage["peakGpuBytes"], "$.resourceUsage.peakGpuBytes")
    string_array_at(root["warnings"], "$.warnings")
    string_array_at(root["limitations"], "$.limitations")
