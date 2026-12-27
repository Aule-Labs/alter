"""Bounded CPU evaluation for local GPT-2 checkpoints.

This module is deliberately separate from OptimizationResult v1. It evaluates
user-supplied sequence or multiple-choice rows and emits descriptive metrics;
it does not select or accept optimizer interventions.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from .errors import EngineError
from .experiments import DEFAULT_BUDGET
from .safetensors import inspect_model

EVALUATION_SCHEMA_VERSION = "1.0"
MAX_EVALUATION_INPUT_BYTES = 4 * 1024 * 1024
MAX_TARGET_TOKENS = 128
ECE_BIN_COUNT = 10


def _fail(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant {value}")


def read_evaluation_request(path: str) -> tuple[dict[str, Any], bytes]:
    """Read a strict, bounded UTF-8 JSON object and preserve its exact bytes."""
    try:
        with Path(path).expanduser().open("rb") as handle:
            payload = handle.read(MAX_EVALUATION_INPUT_BYTES + 1)
    except OSError as exc:
        raise _fail("INVALID_REQUEST", "Could not read evaluation JSON.", reason=str(exc)) from exc
    if len(payload) > MAX_EVALUATION_INPUT_BYTES:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Evaluation JSON exceeds the 4 MiB input limit.", maxBytes=MAX_EVALUATION_INPUT_BYTES)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise _fail("INVALID_REQUEST", "Could not read evaluation JSON.", reason=str(exc)) from exc
    if not isinstance(value, dict):
        raise _fail("INVALID_REQUEST", "Evaluation JSON must contain an object.")
    return value, payload


def _validate_text(value: Any, field: str, *, max_chars: int = 32_768) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_chars:
        raise _fail("INVALID_REQUEST", f"{field} must be a non-empty string no longer than {max_chars} characters.")
    return value


def _validate_evaluation_request(request: Any, *, max_examples: int) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(request, dict):
        raise _fail("INVALID_REQUEST", "Evaluation request must be an object.")
    allowed_keys = {"schemaVersion", "evaluationId", "mode", "examples"}
    if set(request) != allowed_keys:
        raise _fail("INVALID_REQUEST", "Evaluation request must contain exactly schemaVersion, evaluationId, mode, and examples.")
    if request.get("schemaVersion") != EVALUATION_SCHEMA_VERSION:
        raise _fail("INVALID_REQUEST", "Evaluation request schemaVersion must be 1.0.")
    evaluation_id = request.get("evaluationId")
    if not isinstance(evaluation_id, str) or not evaluation_id.strip() or len(evaluation_id) > 128:
        raise _fail("INVALID_REQUEST", "evaluationId must be a non-empty string up to 128 characters.")
    mode = request.get("mode")
    if not isinstance(mode, str) or mode not in {"sequence", "multiple-choice"}:
        raise _fail("INVALID_REQUEST", "mode must be sequence or multiple-choice.")
    examples = request.get("examples")
    if not isinstance(examples, list) or not examples:
        raise _fail("INVALID_REQUEST", "Evaluation request must contain at least one example.")
    if len(examples) > max_examples:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Evaluation request exceeds maxEvaluationExamples.", exampleCount=len(examples), maxEvaluationExamples=max_examples)

    validated: list[dict[str, Any]] = []
    for index, item in enumerate(examples):
        if not isinstance(item, dict):
            raise _fail("INVALID_REQUEST", "Evaluation examples must be objects.", exampleIndex=index)
        input_text = _validate_text(item.get("inputText"), f"examples[{index}].inputText")
        if mode == "sequence":
            if set(item) != {"inputText", "targetText"}:
                raise _fail("INVALID_REQUEST", "Sequence examples must contain exactly inputText and targetText.", exampleIndex=index)
            validated.append({"inputText": input_text, "targetText": _validate_text(item.get("targetText"), f"examples[{index}].targetText")})
            continue

        if set(item) != {"inputText", "options", "targetLabel"}:
            raise _fail("INVALID_REQUEST", "Multiple-choice examples must contain exactly inputText, options, and targetLabel.", exampleIndex=index)
        options = item.get("options")
        if not isinstance(options, list) or not 2 <= len(options) <= 8:
            raise _fail("INVALID_REQUEST", "Multiple-choice examples must have between 2 and 8 options.", exampleIndex=index)
        option_labels: set[str] = set()
        option_texts: set[str] = set()
        checked_options: list[dict[str, str]] = []
        for option_index, option in enumerate(options):
            if not isinstance(option, dict) or set(option) != {"label", "text"}:
                raise _fail("INVALID_REQUEST", "Each option must contain exactly label and text.", exampleIndex=index, optionIndex=option_index)
            label = option.get("label")
            text = _validate_text(option.get("text"), f"examples[{index}].options[{option_index}].text", max_chars=128)
            if not isinstance(label, str) or not label.strip() or len(label) > 16 or label in option_labels:
                raise _fail("INVALID_REQUEST", "Option labels must be unique non-empty strings up to 16 characters.", exampleIndex=index, optionIndex=option_index)
            if text in option_texts:
                raise _fail("INVALID_REQUEST", "Multiple-choice option texts must be unique.", exampleIndex=index, optionIndex=option_index)
            option_labels.add(label)
            option_texts.add(text)
            checked_options.append({"label": label, "text": text})
        target_label = item.get("targetLabel")
        if not isinstance(target_label, str) or target_label not in option_labels:
            raise _fail("INVALID_REQUEST", "targetLabel must name one of the provided options.", exampleIndex=index)
        validated.append({"inputText": input_text, "options": checked_options, "targetLabel": target_label})
    return mode, validated


def _budget_value(value: Any, field: str, default: int, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum or value > default:
        raise _fail("INVALID_REQUEST", f"{field} must be an integer from {minimum} through {default}.", field=field, maximum=default)
    return value


def _encode_text(tokenizer: Any, text: str, *, label: str) -> list[int]:
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
    except Exception as exc:
        raise _fail("INVALID_REQUEST", f"Could not tokenize {label}.", reason=str(exc)) from exc
    if not tokens:
        raise _fail("INVALID_REQUEST", f"{label} must encode to at least one token.")
    return [int(token) for token in tokens]


class _RunBudget:
    def __init__(self, *, max_forward_passes: int, max_operation_ms: int, started: float) -> None:
        self.max_forward_passes = max_forward_passes
        self.deadline = started + max_operation_ms / 1000
        self.forward_passes = 0

    def before_forward(self) -> None:
        if time.monotonic() >= self.deadline:
            raise _fail("OPERATION_TIMEOUT", "Evaluation exceeded its configured operation time.")
        if self.forward_passes >= self.max_forward_passes:
            raise _fail("MEMORY_BUDGET_EXCEEDED", "Evaluation exceeded maxForwardPasses.", maxForwardPasses=self.max_forward_passes)
        self.forward_passes += 1

    def check_after_forward(self) -> None:
        if time.monotonic() >= self.deadline:
            raise _fail("OPERATION_TIMEOUT", "Evaluation exceeded its configured operation time.")


def _sequence_example(
    model: Any,
    tokenizer: Any,
    example: dict[str, Any],
    *,
    torch: Any,
    budget: _RunBudget,
    max_context_tokens: int,
    max_target_tokens: int,
    model_context: int | None,
) -> dict[str, float | int | bool]:
    input_ids = _encode_text(tokenizer, example["inputText"], label="inputText")
    combined_ids = _encode_text(tokenizer, example["inputText"] + example["targetText"], label="inputText and targetText")
    if combined_ids[:len(input_ids)] != input_ids:
        raise _fail("INVALID_REQUEST", "The target text changes tokenization at the input boundary; include a clear whitespace or punctuation boundary.")
    target_ids = combined_ids[len(input_ids):]
    if not target_ids:
        raise _fail("INVALID_REQUEST", "targetText must encode to at least one target token.")
    if len(target_ids) > max_target_tokens:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "targetText exceeds maxTargetTokens.", targetTokens=len(target_ids), maxTargetTokens=max_target_tokens)
    context_tokens = len(combined_ids)
    if context_tokens > max_context_tokens:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Input plus target exceeds maxContextTokens.", actualTokens=context_tokens, maxContextTokens=max_context_tokens)
    if model_context is not None and context_tokens > model_context:
        raise _fail("INVALID_REQUEST", "Input plus target exceeds the model context length.", actualTokens=context_tokens, modelContextLength=model_context)

    encoded = torch.tensor([combined_ids], dtype=torch.long, device="cpu")
    budget.before_forward()
    with torch.inference_mode():
        teacher_logits = model(input_ids=encoded).logits[0]
    budget.check_after_forward()
    if teacher_logits.ndim != 2 or not torch.isfinite(teacher_logits).all().item():
        raise _fail("INTERNAL_ERROR", "The model produced invalid logits during teacher-forced scoring.")
    teacher_logits = teacher_logits.float()
    log_probs = torch.nn.functional.log_softmax(teacher_logits, dim=-1)
    token_nll_values = [-float(log_probs[position - 1, target_id].item()) for position, target_id in enumerate(target_ids, start=len(input_ids))]
    if not all(math.isfinite(value) for value in token_nll_values):
        raise _fail("INTERNAL_ERROR", "The model produced a non-finite token NLL.")

    generated_ids = list(input_ids)
    predicted_target_ids: list[int] = []
    for _ in target_ids:
        generated_input = torch.tensor([generated_ids], dtype=torch.long, device="cpu")
        budget.before_forward()
        with torch.inference_mode():
            next_logits = model(input_ids=generated_input).logits[0, -1]
        budget.check_after_forward()
        if not torch.isfinite(next_logits).all().item():
            raise _fail("INTERNAL_ERROR", "The model produced non-finite logits during greedy sequence evaluation.")
        next_token = int(torch.argmax(next_logits).item())
        predicted_target_ids.append(next_token)
        generated_ids.append(next_token)
        eos = getattr(model.config, "eos_token_id", None)
        if type(eos) is int and next_token == eos:
            break
        if len(generated_ids) > max_context_tokens or model_context is not None and len(generated_ids) > model_context:
            break
    exact_match = predicted_target_ids == target_ids
    total_nll = math.fsum(token_nll_values)
    return {
        "targetTokenCount": len(target_ids),
        "sequenceNll": total_nll,
        "meanTokenNll": total_nll / len(target_ids),
        "exactMatch": exact_match,
    }


def _multiple_choice_example(
    model: Any,
    tokenizer: Any,
    example: dict[str, Any],
    *,
    torch: Any,
    budget: _RunBudget,
    max_context_tokens: int,
    model_context: int | None,
) -> dict[str, Any]:
    input_ids = _encode_text(tokenizer, example["inputText"], label="inputText")
    if len(input_ids) > max_context_tokens:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Multiple-choice input exceeds maxContextTokens.", actualTokens=len(input_ids), maxContextTokens=max_context_tokens)
    if model_context is not None and len(input_ids) > model_context:
        raise _fail("INVALID_REQUEST", "Multiple-choice input exceeds the model context length.", actualTokens=len(input_ids), modelContextLength=model_context)
    options = example["options"]
    option_ids: list[int] = []
    for option in options:
        tokens = _encode_text(tokenizer, option["text"], label=f"option {option['label']}")
        if len(tokens) != 1:
            raise _fail("INVALID_REQUEST", "Multiple-choice option text must encode to exactly one answer token.", label=option["label"], tokenCount=len(tokens))
        option_ids.append(tokens[0])
    if len(set(option_ids)) != len(option_ids):
        raise _fail("INVALID_REQUEST", "Multiple-choice options must map to distinct token IDs.")

    budget.before_forward()
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([input_ids], dtype=torch.long, device="cpu")).logits[0, -1]
    budget.check_after_forward()
    if not torch.isfinite(logits).all().item():
        raise _fail("INTERNAL_ERROR", "The model produced non-finite logits during multiple-choice evaluation.")
    probabilities = torch.softmax(logits.float(), dim=-1)
    candidate = torch.tensor([float(probabilities[token_id].item()) for token_id in option_ids], dtype=torch.float64)
    total = float(candidate.sum().item())
    if not math.isfinite(total) or total <= 0:
        raise _fail("INTERNAL_ERROR", "Multiple-choice candidate probabilities are invalid.")
    candidate = candidate / total
    values = [float(value.item()) for value in candidate]
    prediction_index = max(range(len(values)), key=values.__getitem__)
    target_index = [option["label"] for option in options].index(example["targetLabel"])
    one_hot = [1.0 if index == target_index else 0.0 for index in range(len(options))]
    confidence = values[prediction_index]
    correct = prediction_index == target_index
    brier = math.fsum((probability - actual) ** 2 for probability, actual in zip(values, one_hot, strict=True))
    return {"confidence": confidence, "correct": correct, "brier": brier}


def _calibration_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bins: list[dict[str, Any]] = []
    ece = 0.0
    count = len(rows)
    for index in range(ECE_BIN_COUNT):
        lower = index / ECE_BIN_COUNT
        upper = (index + 1) / ECE_BIN_COUNT
        members = [row for row in rows if lower <= row["confidence"] < upper or index == ECE_BIN_COUNT - 1 and row["confidence"] == 1.0]
        if not members:
            continue
        mean_confidence = math.fsum(row["confidence"] for row in members) / len(members)
        accuracy = sum(bool(row["correct"]) for row in members) / len(members)
        ece += len(members) / count * abs(mean_confidence - accuracy)
        bins.append({"lowerBound": lower, "upperBound": upper, "exampleCount": len(members), "meanConfidence": mean_confidence, "accuracy": accuracy})
    if not math.isfinite(ece):
        raise _fail("INTERNAL_ERROR", "Expected calibration error is not finite.")
    return {"expectedCalibrationError": ece, "brierScore": math.fsum(row["brier"] for row in rows) / count, "bins": bins}


def evaluate_gpt2(
    model_path: str,
    request: dict[str, Any],
    *,
    request_bytes: bytes | None = None,
    max_model_bytes: int = DEFAULT_BUDGET["maxModelBytes"],
    max_cpu_bytes: int = DEFAULT_BUDGET["maxCpuBytes"],
    max_context_tokens: int = DEFAULT_BUDGET["maxContextTokens"],
    max_examples: int = DEFAULT_BUDGET["maxEvaluationExamples"],
    max_target_tokens: int = MAX_TARGET_TOKENS,
    max_forward_passes: int = DEFAULT_BUDGET["maxForwardPasses"],
    max_operation_ms: int = DEFAULT_BUDGET["maxOperationMs"],
) -> dict[str, Any]:
    """Evaluate local GPT-2 sequences or multiple-choice rows on CPU."""
    started = time.monotonic()
    max_model_bytes = _budget_value(max_model_bytes, "maxModelBytes", DEFAULT_BUDGET["maxModelBytes"])
    max_cpu_bytes = _budget_value(max_cpu_bytes, "maxCpuBytes", DEFAULT_BUDGET["maxCpuBytes"])
    max_context_tokens = _budget_value(max_context_tokens, "maxContextTokens", DEFAULT_BUDGET["maxContextTokens"])
    max_examples = _budget_value(max_examples, "maxEvaluationExamples", DEFAULT_BUDGET["maxEvaluationExamples"])
    max_target_tokens = _budget_value(max_target_tokens, "maxTargetTokens", MAX_TARGET_TOKENS)
    max_forward_passes = _budget_value(max_forward_passes, "maxForwardPasses", DEFAULT_BUDGET["maxForwardPasses"])
    max_operation_ms = _budget_value(max_operation_ms, "maxOperationMs", DEFAULT_BUDGET["maxOperationMs"])
    mode, examples = _validate_evaluation_request(request, max_examples=max_examples)
    run_budget = _RunBudget(max_forward_passes=max_forward_passes, max_operation_ms=max_operation_ms, started=started)

    if request_bytes is not None:
        if not isinstance(request_bytes, bytes) or len(request_bytes) > MAX_EVALUATION_INPUT_BYTES:
            raise _fail("INVALID_REQUEST", "request_bytes must be a bounded bytes value.")
        try:
            parsed = json.loads(request_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise _fail("INVALID_REQUEST", "request_bytes do not contain strict evaluation JSON.", reason=str(exc)) from exc
        if parsed != request:
            raise _fail("INVALID_REQUEST", "request_bytes do not match the supplied request object.")
        request_sha256 = hashlib.sha256(request_bytes).hexdigest()
    else:
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        request_sha256 = hashlib.sha256(canonical).hexdigest()

    manifest = inspect_model(model_path, max_model_bytes=max_model_bytes)
    if manifest.get("architecture") != "gpt2":
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Sequence evaluation is verified for GPT-2-compatible models only.", architecture=manifest.get("architecture"))
    estimated_cpu_bytes = manifest["totalFileBytes"] * 3
    if estimated_cpu_bytes > max_cpu_bytes:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Estimated model memory exceeds maxCpuBytes.", estimatedCpuBytes=estimated_cpu_bytes, maxCpuBytes=max_cpu_bytes)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise _fail("BACKEND_UNAVAILABLE", "Native evaluation needs the `alter-engine[native]` dependencies (PyTorch, Transformers, and Safetensors).") from exc

    model_dir = str(Path(model_path).expanduser())
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation="eager").to("cpu").eval()
    except Exception as exc:
        raise _fail("MODEL_INVALID", "Could not load the local GPT-2 checkpoint and tokenizer with remote code disabled.", reason=str(exc)) from exc
    device_names = {str(parameter.device) for parameter in model.parameters()}
    if device_names != {"cpu"}:
        raise _fail("BACKEND_UNAVAILABLE", "Native evaluation is CPU-only; model parameters must remain on CPU.", actualDevices=sorted(device_names))

    model_context = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", None))
    if type(model_context) is not int or model_context <= 0:
        model_context = None
    per_example: list[dict[str, Any]] = []
    if mode == "sequence":
        for example in examples:
            per_example.append(_sequence_example(
                model,
                tokenizer,
                example,
                torch=torch,
                budget=run_budget,
                max_context_tokens=max_context_tokens,
                max_target_tokens=max_target_tokens,
                model_context=model_context,
            ))
        total_tokens = sum(int(row["targetTokenCount"]) for row in per_example)
        total_nll = math.fsum(float(row["sequenceNll"]) for row in per_example)
        mean_token_nll = total_nll / total_tokens
        exact_count = sum(bool(row["exactMatch"]) for row in per_example)
        try:
            sequence_perplexity = math.exp(mean_token_nll)
        except OverflowError as exc:
            raise _fail("INTERNAL_ERROR", "Sequence perplexity exceeds the finite numeric range.") from exc
        metrics = {
            "exampleCount": len(per_example),
            "targetTokenCount": total_tokens,
            "meanSequenceNll": total_nll / len(per_example),
            "meanTokenNll": mean_token_nll,
            "tokenPerplexity": sequence_perplexity,
            "exactMatchCount": exact_count,
            "exactMatchAccuracy": exact_count / len(per_example),
        }
    else:
        for example in examples:
            per_example.append(_multiple_choice_example(
                model,
                tokenizer,
                example,
                torch=torch,
                budget=run_budget,
                max_context_tokens=max_context_tokens,
                model_context=model_context,
            ))
        correct_count = sum(bool(row["correct"]) for row in per_example)
        calibration = _calibration_summary(per_example)
        metrics = {
            "exampleCount": len(per_example),
            "correctCount": correct_count,
            "accuracy": correct_count / len(per_example),
            **calibration,
        }

    elapsed_ms = (time.monotonic() - started) * 1000
    if not all(math.isfinite(float(value)) for value in metrics.values() if isinstance(value, (int, float))):
        raise _fail("INTERNAL_ERROR", "Evaluation produced a non-finite aggregate metric.")
    return {
        "schemaVersion": EVALUATION_SCHEMA_VERSION,
        "operation": "gpt2-evaluation",
        "evaluationId": request["evaluationId"],
        "modelId": manifest.get("modelId"),
        "sourceCheckpointSha256": manifest["checkpointContent"]["sha256"],
        "mode": mode,
        "backend": "pytorch-cpu",
        "inputSha256": request_sha256,
        "metrics": metrics,
        "resourceUsage": {
            "estimatedCpuBytes": estimated_cpu_bytes,
            "maxCpuBytes": max_cpu_bytes,
            "maxContextTokens": max_context_tokens,
            "maxTargetTokens": max_target_tokens,
            "forwardPasses": run_budget.forward_passes,
            "maxForwardPasses": max_forward_passes,
            "modelLoads": 1,
            "elapsedMs": elapsed_ms,
        },
        "limitations": [
            "Metrics describe only the supplied examples and do not establish benchmark quality or broad capability improvement.",
            "Multiple-choice probabilities are normalized over the provided options; ECE uses ten fixed equal-width confidence bins.",
            "The model is evaluated on CPU; no GPU backend is used.",
        ],
    }
