from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .adapters import capabilities_for_architecture
from .errors import EngineError
from .experiments import (
    DEFAULT_BUDGET,
    _aggregate,
    _budget,
    _evaluate_example,
    _fail,
    _install_intervention,
    _make_limit_check,
    _metric_row_value,
    _require_cpu_device,
    _resolve_target,
    _tokenize_example,
)
from .family_adapters import detect_adapter
from .safetensors import inspect_model

_MAX_SEARCH_CANDIDATES = 8
_MAX_SEARCH_ITERATIONS = 8
_MAX_STATISTICAL_RESAMPLES = 10_000
_MIN_STATISTICAL_RESAMPLES = 128
_MAX_SEARCH_LAYERS = 1024
_MAX_MLP_WIDTH = 1_000_000
_MAX_ATTENTION_HEADS = 1024
_MAX_ACTIVATION_SCALES = 16
_MAX_EVALUATION_TEXT_CHARS = 16_384
_SUPPORTED_OPTIMIZER_METRICS = {
    "target-token-probability",
    "logit-difference",
    "cross-entropy",
}
_SUPPORTED_SEARCH_KINDS = (
    "mlp-channel-ablation",
    "attention-head-ablation",
    "layer-contribution-ablation",
    "activation-scaling",
)


class _CandidateRejected(Exception):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def _finite_number(value: Any, *, label: str, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _fail("INVALID_REQUEST", f"{label} must be a finite number.")
    number = float(value)
    if minimum is not None and number < minimum or maximum is not None and number > maximum:
        raise _fail("INVALID_REQUEST", f"{label} is outside the supported range.", minimum=minimum, maximum=maximum)
    return number


def _jcs_evaluation_bytes(evaluation: dict[str, Any]) -> bytes:
    """Encode the restricted EvaluationSpec profile using RFC 8785/JCS bytes.

    This request profile contains only ASCII property names, strings, arrays,
    objects, and safe integer values. Restricting it to those JSON values keeps
    the canonicalization exact without introducing a second JSON dependency.
    """

    def check(value: Any) -> None:
        if value is None or type(value) is bool:
            return
        if type(value) is int:
            if abs(value) > 2**53 - 1:
                raise _fail("INVALID_REQUEST", "EvaluationSpec integers must be within the JCS safe integer range.")
            return
        if isinstance(value, str):
            if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
                raise _fail("INVALID_REQUEST", "EvaluationSpec strings cannot contain unpaired UTF-16 surrogates.")
            return
        if isinstance(value, list):
            for item in value:
                check(item)
            return
        if isinstance(value, dict):
            if any(not isinstance(key, str) or any(ord(character) > 0x7F for character in key) for key in value):
                raise _fail("INVALID_REQUEST", "EvaluationSpec property names must be ASCII for the supported JCS profile.")
            for item in value.values():
                check(item)
            return
        raise _fail("INVALID_REQUEST", "EvaluationSpec contains a value outside the supported canonical JSON profile.")

    check(evaluation)
    return json.dumps(evaluation, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _dataset_descriptor(value: Any, evaluation: dict[str, Any], *, label: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise _fail("INVALID_REQUEST", f"{label}.dataset is required.")
    expected_keys = {"datasetId", "revision", "split", "source", "examplesSha256"}
    if set(value) != expected_keys:
        raise _fail("INVALID_REQUEST", f"{label}.dataset must contain exactly datasetId, revision, split, source, and examplesSha256.")
    descriptor = {}
    for key, maximum in (("datasetId", 128), ("revision", 128), ("split", 64), ("source", 512)):
        item = value[key]
        if not isinstance(item, str) or not item.strip() or len(item) > maximum:
            raise _fail("INVALID_REQUEST", f"{label}.dataset.{key} must be a non-empty bounded string.")
        descriptor[key] = item
    source = descriptor["source"]
    if source != "user-supplied":
        try:
            parsed_source = urlsplit(source)
        except ValueError as exc:
            raise _fail("INVALID_REQUEST", f"{label}.dataset.source is not a valid HTTP(S) URI.") from exc
        if parsed_source.scheme.casefold() not in {"http", "https"} or not parsed_source.netloc or any(character.isspace() for character in source) or parsed_source.username is not None or parsed_source.password is not None:
            raise _fail("INVALID_REQUEST", f"{label}.dataset.source must be a stable HTTP(S) URI without embedded credentials or user-supplied.")
    digest = value["examplesSha256"]
    if not isinstance(digest, str) or len(digest) != 64 or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise _fail("INVALID_REQUEST", f"{label}.dataset.examplesSha256 must be lowercase SHA-256 hex.")
    actual_digest = hashlib.sha256(_jcs_evaluation_bytes(evaluation)).hexdigest()
    if digest != actual_digest:
        raise _fail(
            "INVALID_REQUEST",
            f"{label}.dataset.examplesSha256 does not match the canonical EvaluationSpec bytes.",
            expectedSha256=actual_digest,
        )
    descriptor["examplesSha256"] = digest
    return descriptor


def _evaluation_examples(value: Any, *, label: str, max_examples: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail("INVALID_REQUEST", f"{label} must be an evaluation object.")
    allowed_keys = {"metric", "examples", "negativeTokenId", "negativeTokenText", "seed"}
    if set(value).difference(allowed_keys):
        raise _fail("INVALID_REQUEST", f"{label} contains unsupported EvaluationSpec fields.", unsupportedFields=sorted(set(value).difference(allowed_keys)))
    metric = value.get("metric")
    if metric not in _SUPPORTED_OPTIMIZER_METRICS:
        raise _fail(
            "OPERATION_UNSUPPORTED",
            "Autonomous optimization requires a directly paired target-token probability, logit-difference, or cross-entropy metric.",
            label=label,
            metric=metric,
        )
    examples = value.get("examples")
    if not isinstance(examples, list) or not examples or len(examples) > max_examples:
        raise _fail("INVALID_REQUEST", f"{label}.examples must be a non-empty bounded list.", maxExamples=max_examples)
    has_negative_id = "negativeTokenId" in value
    has_negative_text = "negativeTokenText" in value
    if metric == "logit-difference" and has_negative_id == has_negative_text:
        raise _fail("INVALID_REQUEST", f"{label} logit-difference requires exactly one negative token field.")
    if metric != "logit-difference" and (has_negative_id or has_negative_text):
        raise _fail("INVALID_REQUEST", f"{label} negative token fields are only valid for logit-difference.")
    if has_negative_id and (type(value["negativeTokenId"]) is not int or value["negativeTokenId"] < 0 or value["negativeTokenId"] > 2**53 - 1):
        raise _fail("INVALID_REQUEST", f"{label}.negativeTokenId must be a non-negative integer.")
    if has_negative_text and (not isinstance(value["negativeTokenText"], str) or not value["negativeTokenText"] or len(value["negativeTokenText"]) > 4096):
        raise _fail("INVALID_REQUEST", f"{label}.negativeTokenText must be a non-empty string up to 4096 characters.")
    if "seed" in value and (type(value["seed"]) is not int or not 0 <= value["seed"] <= 2**53 - 1):
        raise _fail("INVALID_REQUEST", f"{label}.seed must be a non-negative JCS safe integer.")
    for index, example in enumerate(examples):
        if not isinstance(example, dict) or set(example).difference({"inputText", "targetTokenId", "targetText"}) or not isinstance(example.get("inputText"), str) or not example["inputText"]:
            raise _fail("INVALID_REQUEST", f"{label}.examples entries require non-empty inputText.", exampleIndex=index)
        if len(example["inputText"]) > _MAX_EVALUATION_TEXT_CHARS:
            raise _fail("MEMORY_BUDGET_EXCEEDED", f"{label}.examples inputText exceeds the bounded character limit.", exampleIndex=index, maxCharacters=_MAX_EVALUATION_TEXT_CHARS)
        has_id = "targetTokenId" in example
        has_text = "targetText" in example
        if has_id == has_text:
            raise _fail("INVALID_REQUEST", f"{label}.examples entries require exactly one targetTokenId or targetText.", exampleIndex=index)
        if has_id and (type(example["targetTokenId"]) is not int or not 0 <= example["targetTokenId"] <= 2**53 - 1):
            raise _fail("INVALID_REQUEST", f"{label}.examples targetTokenId must be a non-negative JCS safe integer.", exampleIndex=index)
        if has_text and (not isinstance(example["targetText"], str) or not example["targetText"].strip() or len(example["targetText"]) > 4096):
            raise _fail("INVALID_REQUEST", f"{label}.examples targetText must be a non-empty string up to 4096 characters.", exampleIndex=index)
    input_texts = [example["inputText"] for example in examples]
    if len(input_texts) != len(set(input_texts)):
        raise _fail("INVALID_REQUEST", f"{label}.examples must not repeat inputText within one evaluation set.")
    # Force canonicalization now so unsupported string encodings fail before
    # any local weight file is loaded by Transformers.
    _jcs_evaluation_bytes(value)
    return value


def _example_key(example: dict[str, Any], evaluation: dict[str, Any]) -> tuple[str, str, str, str, str]:
    if "targetTokenId" in example:
        target_kind, target = "id", str(example["targetTokenId"])
    else:
        target_kind, target = "text", str(example["targetText"])
    if "negativeTokenId" in evaluation:
        negative_kind, negative = "id", str(evaluation["negativeTokenId"])
    elif "negativeTokenText" in evaluation:
        negative_kind, negative = "text", str(evaluation["negativeTokenText"])
    else:
        negative_kind, negative = "", ""
    return str(example["inputText"]), target_kind, target, negative_kind, negative


def _validate_split_independence(
    development: dict[str, Any],
    development_regressions: list[dict[str, Any]],
    held_out: dict[str, Any],
    held_out_regressions: list[dict[str, Any]],
) -> None:
    development_sets = [development, *(item["evaluation"] for item in development_regressions)]
    held_out_sets = [held_out, *(item["evaluation"] for item in held_out_regressions)]
    development_keys = {_example_key(example, evaluation) for evaluation in development_sets for example in evaluation["examples"]}
    held_out_keys = {_example_key(example, evaluation) for evaluation in held_out_sets for example in evaluation["examples"]}
    development_inputs = [example["inputText"] for evaluation in development_sets for example in evaluation["examples"]]
    held_out_inputs = [example["inputText"] for evaluation in held_out_sets for example in evaluation["examples"]]
    if len(development_inputs) != len(set(development_inputs)):
        raise _fail("INVALID_REQUEST", "Objective and development regression sets must not repeat inputText across sets.")
    if len(held_out_inputs) != len(set(held_out_inputs)):
        raise _fail("INVALID_REQUEST", "Held-out objective and regression sets must not repeat inputText across sets.")
    prompt_overlap = set(development_inputs).intersection(held_out_inputs)
    if prompt_overlap:
        raise _fail(
            "INVALID_REQUEST",
            "Development and held-out inputText values must be disjoint, even when target tokens differ.",
            overlappingInputCount=len(prompt_overlap),
        )
    overlap = development_keys.intersection(held_out_keys)
    if overlap:
        raise _fail(
            "INVALID_REQUEST",
            "Development and held-out example keys must be disjoint; the held-out sets are reserved for the final gate.",
            overlappingExampleCount=len(overlap),
        )


def _parse_regression_sets(value: Any, *, label: str, max_examples: int) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise _fail("INVALID_REQUEST", f"{label} must be a list.")
    names: set[str] = set()
    result = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise _fail("INVALID_REQUEST", f"{label} entries must be objects.", setIndex=index)
        if set(item) != {"name", "evaluation", "direction", "maxWorsening"}:
            raise _fail("INVALID_REQUEST", f"{label} entries must contain exactly name, evaluation, direction, and maxWorsening.", setIndex=index)
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 96 or name in names:
            raise _fail("INVALID_REQUEST", f"{label} names must be unique non-empty strings up to 96 characters.", setIndex=index)
        names.add(name)
        direction = item.get("direction")
        if direction not in {"maximize", "minimize"}:
            raise _fail("INVALID_REQUEST", f"{label} direction must be maximize or minimize.", setName=name)
        max_worsening = _finite_number(item.get("maxWorsening"), label=f"{label}[{name}].maxWorsening", minimum=0.0)
        evaluation_set = item.get("evaluation")
        if not isinstance(evaluation_set, dict) or set(evaluation_set) != {"evaluation", "dataset"}:
            raise _fail("INVALID_REQUEST", f"{label}[{name}].evaluation must contain evaluation and dataset.")
        evaluation = _evaluation_examples(evaluation_set.get("evaluation"), label=f"{label}[{name}].evaluation.evaluation", max_examples=max_examples)
        descriptor = _dataset_descriptor(evaluation_set.get("dataset"), evaluation, label=f"{label}[{name}].evaluation")
        result.append({"name": name, "direction": direction, "maxWorsening": max_worsening, "evaluation": evaluation, "dataset": descriptor})
    return result


def _candidate_id(candidate: dict[str, Any]) -> str:
    payload = json.dumps(candidate, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "cand-" + hashlib.sha256(payload).hexdigest()[:16]


def _candidate_generator(kind: str, layers: Sequence[int], *, mlp_width: int, attention_heads: int, scales: list[float]) -> Iterator[dict[str, Any]]:
    if kind == "mlp-channel-ablation":
        for neuron in range(mlp_width):
            for layer in layers:
                yield {"kind": kind, "layer": layer, "neuron": neuron}
    elif kind == "attention-head-ablation":
        for head in range(attention_heads):
            for layer in layers:
                yield {"kind": kind, "layer": layer, "head": head}
    elif kind == "layer-contribution-ablation":
        for component in ("attn", "mlp"):
            for layer in layers:
                yield {"kind": kind, "layer": layer, "component": component}
    elif kind == "activation-scaling":
        for scale in scales:
            for component in ("attn", "mlp"):
                for layer in layers:
                    yield {"kind": kind, "layer": layer, "component": component, "scale": scale}


def _generate_candidates(manifest: dict[str, Any], search_space: Any, budget: dict[str, int]) -> list[dict[str, Any]]:
    if not isinstance(search_space, dict):
        raise _fail("INVALID_REQUEST", "searchSpace must be an object.")
    allowed_search_keys = {"interventionKinds", "layers", "maxCandidates", "activationScales"}
    unsupported_search_keys = set(search_space).difference(allowed_search_keys)
    if unsupported_search_keys:
        raise _fail("INVALID_REQUEST", "searchSpace contains unsupported properties.", unsupportedProperties=sorted(unsupported_search_keys))
    kinds = search_space.get("interventionKinds")
    if not isinstance(kinds, list) or not kinds or len(kinds) > len(_SUPPORTED_SEARCH_KINDS) or any(not isinstance(kind, str) for kind in kinds):
        raise _fail("INVALID_REQUEST", "searchSpace.interventionKinds must be a non-empty list of at most four supported intervention kinds.")
    unsupported = sorted(set(kinds).difference(_SUPPORTED_SEARCH_KINDS))
    if unsupported:
        raise _fail("OPERATION_UNSUPPORTED", "The optimizer cannot generate candidates for one or more requested intervention kinds.", unsupportedKinds=unsupported)
    if len(set(kinds)) != len(kinds):
        raise _fail("INVALID_REQUEST", "searchSpace.interventionKinds must not contain duplicates.")
    max_candidates = search_space.get("maxCandidates")
    maximum = min(_MAX_SEARCH_CANDIDATES, budget["maxCandidateComponents"])
    if type(max_candidates) is not int or max_candidates < 1 or max_candidates > maximum:
        raise _fail("INVALID_REQUEST", "searchSpace.maxCandidates must be between 1 and the bounded candidate limit.", maxCandidatesLimit=maximum)

    details = manifest.get("architectureDetails", {})
    layer_count = details.get("layers")
    mlp_width = details.get("mlpSize")
    attention_heads = details.get("attentionHeads")
    if any(type(value) is not int or value < 1 for value in (layer_count, mlp_width, attention_heads)):
        raise _fail("MODEL_INVALID", "GPT-2 model metadata must include valid layer, MLP, and attention dimensions.")
    if layer_count > _MAX_SEARCH_LAYERS or mlp_width > _MAX_MLP_WIDTH or attention_heads > _MAX_ATTENTION_HEADS:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "GPT-2 search dimensions exceed the bounded candidate generator.", maxLayers=_MAX_SEARCH_LAYERS, maxMlpWidth=_MAX_MLP_WIDTH, maxAttentionHeads=_MAX_ATTENTION_HEADS)
    selected_layers = search_space.get("layers")
    if selected_layers is None:
        layers = range(layer_count)
    else:
        if not isinstance(selected_layers, list) or not selected_layers or len(selected_layers) > _MAX_SEARCH_LAYERS or any(type(layer) is not int for layer in selected_layers):
            raise _fail("INVALID_REQUEST", "searchSpace.layers must be a non-empty list of at most 1024 integer layer indices when provided.")
        if len(set(selected_layers)) != len(selected_layers):
            raise _fail("INVALID_REQUEST", "searchSpace.layers must not contain duplicates.")
        layers = sorted(selected_layers)
        if any(layer < 0 or layer >= layer_count for layer in layers):
            raise _fail("INVALID_REQUEST", "searchSpace.layers contains a layer outside the model.", layerCount=layer_count)

    scales_value = search_space.get("activationScales", [0.5, 1.5])
    if not isinstance(scales_value, list) or not scales_value or len(scales_value) > _MAX_ACTIVATION_SCALES:
        raise _fail("INVALID_REQUEST", "searchSpace.activationScales must be a non-empty list of at most 16 values when provided.")
    scales = [_finite_number(scale, label="searchSpace.activationScales entry", minimum=-100, maximum=100) for scale in scales_value]
    if len(set(scales)) != len(scales):
        raise _fail("INVALID_REQUEST", "searchSpace.activationScales must not contain duplicates.")
    if "activation-scaling" not in kinds and "activationScales" in search_space:
        raise _fail("INVALID_REQUEST", "activationScales is only valid when activation-scaling is requested.")

    requested = set(kinds)
    ordered_kinds = [kind for kind in _SUPPORTED_SEARCH_KINDS if kind in requested]
    generators = [_candidate_generator(kind, layers, mlp_width=mlp_width, attention_heads=attention_heads, scales=scales) for kind in ordered_kinds]
    candidates: list[dict[str, Any]] = []
    exhausted = [False] * len(generators)
    while len(candidates) < max_candidates and not all(exhausted):
        for index, iterator in enumerate(generators):
            if exhausted[index] or len(candidates) >= max_candidates:
                continue
            try:
                candidate = next(iterator)
            except StopIteration:
                exhausted[index] = True
                continue
            candidates.append(candidate)
    if not candidates:
        raise _fail("INVALID_REQUEST", "searchSpace produced no candidate interventions.")
    return candidates


def _validate_request(request: Any, manifest: dict[str, Any], budget: dict[str, int]) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise _fail("INVALID_REQUEST", "Autonomous optimization request must be an object.")
    required_keys = {
        "schemaVersion", "optimizationId", "modelId", "objective", "development",
        "developmentRegressionSets", "heldOut", "heldOutRegressionSets", "searchSpace",
        "maxIterations", "statisticalTest", "resourceBudget",
    }
    if set(request) != required_keys:
        raise _fail("INVALID_REQUEST", "Autonomous optimization request must contain the exact v1 fields.", missingFields=sorted(required_keys.difference(request)), unsupportedFields=sorted(set(request).difference(required_keys)))
    if request.get("schemaVersion") != "1.0":
        raise _fail("INVALID_REQUEST", "schemaVersion must be 1.0.")
    for key in ("optimizationId", "modelId"):
        value = request.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 128:
            raise _fail("INVALID_REQUEST", f"{key} must be a non-empty string up to 128 characters.")
    if request["modelId"] != manifest["modelId"]:
        raise _fail("MODEL_INVALID", "request.modelId does not match the inspected local checkpoint.", requestModelId=request["modelId"], checkpointModelId=manifest["modelId"])
    if not isinstance(request.get("resourceBudget"), dict) or set(request["resourceBudget"]) != set(DEFAULT_BUDGET):
        raise _fail("INVALID_REQUEST", "resourceBudget must contain every v1 resource field exactly once.")
    if type(request["resourceBudget"]["maxGpuBytes"]) is not int or request["resourceBudget"]["maxGpuBytes"] != 0:
        raise _fail("INVALID_REQUEST", "Native autonomous optimization is CPU-only; resourceBudget.maxGpuBytes must be zero.")
    for key, maximum in DEFAULT_BUDGET.items():
        if key == "maxGpuBytes":
            continue
        value = request["resourceBudget"][key]
        if type(value) is not int or value < 1 or value > maximum or value > 2**53 - 1:
            raise _fail("INVALID_REQUEST", "resourceBudget exceeds an optimizer v1 hard bound.", field=key, minimum=1, maximum=maximum)
    objective = request.get("objective")
    if not isinstance(objective, dict):
        raise _fail("INVALID_REQUEST", "objective must be an object.")
    if set(objective) != {"metric", "direction", "minimumHeldOutImprovement"}:
        raise _fail("INVALID_REQUEST", "objective must contain exactly metric, direction, and minimumHeldOutImprovement.")
    metric = objective.get("metric")
    direction = objective.get("direction")
    if metric not in _SUPPORTED_OPTIMIZER_METRICS or direction not in {"maximize", "minimize"}:
        raise _fail("INVALID_REQUEST", "objective requires a paired metric and maximize/minimize direction.")
    minimum_improvement = _finite_number(objective.get("minimumHeldOutImprovement"), label="objective.minimumHeldOutImprovement", minimum=0.0)
    max_examples = budget["maxEvaluationExamples"]
    development_set = request.get("development")
    held_out_set = request.get("heldOut")
    if not isinstance(development_set, dict) or set(development_set) != {"evaluation", "dataset"}:
        raise _fail("INVALID_REQUEST", "development must contain evaluation and dataset.")
    if not isinstance(held_out_set, dict) or set(held_out_set) != {"evaluation", "dataset"}:
        raise _fail("INVALID_REQUEST", "heldOut must contain evaluation and dataset.")
    development = _evaluation_examples(development_set.get("evaluation"), label="development.evaluation", max_examples=max_examples)
    held_out = _evaluation_examples(held_out_set.get("evaluation"), label="heldOut.evaluation", max_examples=max_examples)
    development_dataset = _dataset_descriptor(development_set.get("dataset"), development, label="development")
    held_out_dataset = _dataset_descriptor(held_out_set.get("dataset"), held_out, label="heldOut")
    if development["metric"] != metric or held_out["metric"] != metric:
        raise _fail("INVALID_REQUEST", "development and heldOut metrics must match objective.metric.")
    if (development_dataset["datasetId"], development_dataset["revision"], development_dataset["split"]) == (held_out_dataset["datasetId"], held_out_dataset["revision"], held_out_dataset["split"]):
        raise _fail("INVALID_REQUEST", "Objective development and heldOut must have distinct dataset split identities.")
    development_regressions = _parse_regression_sets(request.get("developmentRegressionSets", []), label="developmentRegressionSets", max_examples=max_examples)
    held_out_regressions = _parse_regression_sets(request.get("heldOutRegressionSets", []), label="heldOutRegressionSets", max_examples=max_examples)
    if not held_out_regressions:
        raise _fail("INVALID_REQUEST", "At least one named heldOutRegressionSet is required for an optimizer request.")
    _validate_split_independence(development, development_regressions, held_out, held_out_regressions)
    dataset_descriptors = [
        development_dataset,
        held_out_dataset,
        *(item["dataset"] for item in development_regressions),
        *(item["dataset"] for item in held_out_regressions),
    ]
    dataset_identities = [
        (item["datasetId"], item["revision"], item["split"])
        for item in dataset_descriptors
    ]
    if len(dataset_identities) != len(set(dataset_identities)):
        raise _fail("INVALID_REQUEST", "Each objective and named regression set must have a distinct dataset split identity.")

    total_examples = sum(len(item["examples"]) for item in (development, held_out))
    total_examples += sum(len(item["evaluation"]["examples"]) for item in (*development_regressions, *held_out_regressions))
    if total_examples > max_examples:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Combined development and held-out examples exceed maxEvaluationExamples.", exampleCount=total_examples, maxEvaluationExamples=max_examples)

    max_iterations = request.get("maxIterations")
    if type(max_iterations) is not int or max_iterations < 1 or max_iterations > _MAX_SEARCH_ITERATIONS:
        raise _fail("INVALID_REQUEST", "maxIterations must be between 1 and 8.")
    statistical_test = request.get("statisticalTest")
    if not isinstance(statistical_test, dict):
        raise _fail("INVALID_REQUEST", "statisticalTest must include alpha, seed, and resamples.")
    if set(statistical_test) != {"alpha", "seed", "resamples"}:
        raise _fail("INVALID_REQUEST", "statisticalTest must contain exactly alpha, seed, and resamples.")
    alpha = _finite_number(statistical_test.get("alpha"), label="statisticalTest.alpha", minimum=0.0001, maximum=0.05)
    seed = statistical_test.get("seed")
    resamples = statistical_test.get("resamples")
    if type(seed) is not int or seed < 0 or seed > 2**53 - 1:
        raise _fail("INVALID_REQUEST", "statisticalTest.seed must be a non-negative JCS safe integer.")
    if type(resamples) is not int or not _MIN_STATISTICAL_RESAMPLES <= resamples <= _MAX_STATISTICAL_RESAMPLES:
        raise _fail("INVALID_REQUEST", "statisticalTest.resamples must be between 128 and 10000.")

    max_candidates = request.get("searchSpace", {}).get("maxCandidates") if isinstance(request.get("searchSpace"), dict) else None
    candidate_limit = min(_MAX_SEARCH_CANDIDATES, budget["maxCandidateComponents"])
    if type(max_candidates) is not int or not 1 <= max_candidates <= candidate_limit:
        raise _fail("INVALID_REQUEST", "searchSpace.maxCandidates must be set within the bounded candidate limit.", maxCandidatesLimit=candidate_limit)
    candidates = _generate_candidates(manifest, request.get("searchSpace"), budget)
    iterations = min(max_iterations, len(candidates))
    candidate_evaluations = sum(len(candidates) - index for index in range(iterations))
    development_example_count = len(development["examples"]) + sum(len(item["evaluation"]["examples"]) for item in development_regressions)
    held_out_example_count = len(held_out["examples"]) + sum(len(item["evaluation"]["examples"]) for item in held_out_regressions)
    required_forward_passes = candidate_evaluations * development_example_count * 2 + held_out_example_count * 2
    if required_forward_passes > budget["maxForwardPasses"]:
        raise _fail(
            "MEMORY_BUDGET_EXCEEDED",
            "The bounded optimizer search and final held-out gate exceed maxForwardPasses.",
            requiredForwardPasses=required_forward_passes,
            maxForwardPasses=budget["maxForwardPasses"],
        )
    return {
        "objective": {"metric": metric, "direction": direction, "minimumHeldOutImprovement": minimum_improvement},
        "development": development,
        "developmentDataset": development_dataset,
        "developmentRegressionSets": development_regressions,
        "heldOut": held_out,
        "heldOutDataset": held_out_dataset,
        "heldOutRegressionSets": held_out_regressions,
        "searchSpace": request["searchSpace"],
        "candidates": candidates,
        "maxIterations": iterations,
        "statisticalTest": {"alpha": alpha, "seed": seed, "resamples": resamples},
        "totalExamples": total_examples,
        "requiredForwardPasses": required_forward_passes,
    }


def _prepare_evaluation(evaluation: dict[str, Any], tokenizer: Any, model: Any, budget: dict[str, int], check_limits: Callable[[], None]) -> dict[str, Any]:
    metric = evaluation["metric"]
    prepared = []
    for example in evaluation["examples"]:
        check_limits()
        target_id, _ = _resolve_target(example, tokenizer, model.config.vocab_size)
        encoded = _tokenize_example(tokenizer, example["inputText"], budget, model)
        prepared.append((example["inputText"], target_id, encoded))
    negative_token_id = None
    if metric == "logit-difference":
        negative_spec = {"targetTokenId": evaluation["negativeTokenId"]} if "negativeTokenId" in evaluation else {"targetText": evaluation["negativeTokenText"]}
        negative_token_id, _ = _resolve_target(negative_spec, tokenizer, model.config.vocab_size)
    return {"metric": metric, "examples": prepared, "negativeTokenId": negative_token_id}


def _evaluate_prepared(
    prepared: dict[str, Any],
    *,
    model: Any,
    tokenizer: Any,
    torch: Any,
    device: Any,
    check_limits: Callable[[], None],
    count_forward_pass: Callable[[], None],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for text, target_id, encoded in prepared["examples"]:
        check_limits()
        count_forward_pass()
        row = _evaluate_example(
            model,
            tokenizer,
            text,
            target_id,
            device,
            torch,
            encoded,
            metric=prepared["metric"],
            negative_token_id=prepared["negativeTokenId"],
        )
        rows.append(row)
        check_limits()
    aggregate = _aggregate(rows, prepared["metric"])
    return {"metric": aggregate["metric"], "value": aggregate["value"], "exampleCount": len(rows)}, rows


def _directional_improvement(baseline: float, modified: float, direction: str) -> float:
    return modified - baseline if direction == "maximize" else baseline - modified


def _regression_row(name: str, baseline: dict[str, Any], modified: dict[str, Any], direction: str, max_worsening: float) -> dict[str, Any]:
    worsening = baseline["value"] - modified["value"] if direction == "maximize" else modified["value"] - baseline["value"]
    return {
        "name": name,
        "baseline": baseline,
        "modified": modified,
        "orientedWorsening": worsening,
        "maxWorsening": max_worsening,
        "passed": worsening <= max_worsening,
    }


def _install_stack(model: Any, stack: list[dict[str, Any]], torch: Any, family_adapter: Any) -> list[Any]:
    handles = []
    try:
        for intervention in stack:
            handles.extend(_install_intervention(model, intervention, torch, family_adapter))
    except BaseException:
        for handle in reversed(handles):
            handle.remove()
        raise
    return handles


def _remove_handles(handles: list[Any]) -> None:
    first_error: Exception | None = None
    for handle in reversed(handles):
        try:
            handle.remove()
        except Exception as exc:  # noqa: BLE001 - continue cleanup for every registered handle
            if first_error is None:
                first_error = exc
    handles.clear()
    if first_error is not None:
        raise _fail("INTERNAL_ERROR", "One or more temporary optimizer hooks or masks could not be removed.", reason=str(first_error)) from first_error


def _evaluate_collection(
    evaluations: list[tuple[str, dict[str, Any]]],
    *,
    model: Any,
    tokenizer: Any,
    torch: Any,
    device: Any,
    check_limits: Callable[[], None],
    count_forward_pass: Callable[[], None],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    aggregates: dict[str, dict[str, Any]] = {}
    rows: dict[str, list[dict[str, Any]]] = {}
    for name, prepared in evaluations:
        aggregate, result_rows = _evaluate_prepared(
            prepared,
            model=model,
            tokenizer=tokenizer,
            torch=torch,
            device=device,
            check_limits=check_limits,
            count_forward_pass=count_forward_pass,
        )
        aggregates[name] = aggregate
        rows[name] = result_rows
    return aggregates, rows


def _evaluate_candidate(
    candidate: dict[str, Any],
    selected_stack: list[dict[str, Any]],
    *,
    model_path: str,
    adapter: Any,
    tokenizer: Any,
    request: dict[str, Any],
    budget: dict[str, int],
    torch: Any,
    device: Any,
    check_limits: Callable[[], None],
    count_model_load: Callable[[], None],
    count_forward_pass: Callable[[], None],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    check_limits()
    count_model_load()
    model = adapter.load_local(model_path, device="cpu", max_model_bytes=budget["maxModelBytes"])
    model.to(device)
    model.eval()
    evaluations = [("objective", request["development"])] + [
        (f"regression:{item['name']}", item["evaluation"])
        for item in request["developmentRegressionSets"]
    ]
    prepared = [(name, _prepare_evaluation(evaluation, tokenizer, model, budget, check_limits)) for name, evaluation in evaluations]
    active_handles: list[Any] = []
    candidate_handles: list[Any] = []
    try:
        active_handles = _install_stack(model, selected_stack, torch, adapter)
        baseline_aggregates, _ = _evaluate_collection(
            prepared,
            model=model,
            tokenizer=tokenizer,
            torch=torch,
            device=device,
            check_limits=check_limits,
            count_forward_pass=count_forward_pass,
        )
        try:
            candidate_handles = _install_intervention(model, candidate, torch, adapter)
            modified_aggregates, _ = _evaluate_collection(
                prepared,
                model=model,
                tokenizer=tokenizer,
                torch=torch,
                device=device,
                check_limits=check_limits,
                count_forward_pass=count_forward_pass,
            )
        except EngineError as exc:
            if exc.code in {"INVALID_REQUEST", "INTERNAL_ERROR", "OPERATION_UNSUPPORTED"}:
                raise _CandidateRejected(exc.code, exc.message) from exc
            raise
    finally:
        _remove_handles(candidate_handles)
        _remove_handles(active_handles)

    objective = request["objective"]
    baseline = baseline_aggregates["objective"]
    modified = modified_aggregates["objective"]
    development = {
        "baseline": baseline,
        "modified": modified,
        "orientedImprovement": _directional_improvement(baseline["value"], modified["value"], objective["direction"]),
        "exampleCount": baseline["exampleCount"],
    }
    regressions = []
    for item in request["developmentRegressionSets"]:
        regressions.append(
            _regression_row(
                item["name"],
                baseline_aggregates[f"regression:{item['name']}"],
                modified_aggregates[f"regression:{item['name']}"],
                item["direction"],
                item["maxWorsening"],
            )
        )
    return development, regressions


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise _fail("INTERNAL_ERROR", "Statistical resampling produced no values.")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _paired_statistics(deltas: list[float], *, threshold: float, alpha: float, seed: int, resamples: int) -> dict[str, Any]:
    base = {
        "method": "paired-sign-flip-permutation+paired-bootstrap-percentile",
        "alpha": alpha,
        "seed": seed,
        "resamples": resamples,
        "sampleCount": len(deltas),
        "pValue": None,
        "oneSidedLowerConfidenceBound": None,
    }
    if len(deltas) < 2:
        return base
    centered = [delta - threshold for delta in deltas]
    observed_centered_mean = math.fsum(centered) / len(centered)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(resamples):
        permuted = math.fsum(value if rng.getrandbits(1) else -value for value in centered) / len(centered)
        if permuted >= observed_centered_mean:
            extreme += 1
    p_value = (extreme + 1) / (resamples + 1)

    bootstrap_means = []
    for _ in range(resamples):
        bootstrap_means.append(math.fsum(deltas[rng.randrange(len(deltas))] for _ in range(len(deltas))) / len(deltas))
    lower_bound = _quantile(bootstrap_means, alpha)
    base["pValue"] = p_value
    base["oneSidedLowerConfidenceBound"] = lower_bound
    return base


def _statistics_supported(statistics: dict[str, Any], *, observed_improvement: float, threshold: float) -> bool:
    return (
        statistics["sampleCount"] >= 2
        and observed_improvement > threshold
        and statistics["pValue"] is not None
        and statistics["pValue"] <= statistics["alpha"]
        and statistics["oneSidedLowerConfidenceBound"] is not None
        and statistics["oneSidedLowerConfidenceBound"] > threshold
    )


def _final_gate(
    request: dict[str, Any],
    baseline_aggregates: dict[str, dict[str, Any]],
    modified_aggregates: dict[str, dict[str, Any]],
    baseline_rows: dict[str, list[dict[str, Any]]],
    modified_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    objective = request["objective"]
    baseline = baseline_aggregates["objective"]
    modified = modified_aggregates["objective"]
    improvement = _directional_improvement(baseline["value"], modified["value"], objective["direction"])
    paired_improvements = [
        _directional_improvement(
            _metric_row_value(base_row, objective["metric"]),
            _metric_row_value(modified_row, objective["metric"]),
            objective["direction"],
        )
        for base_row, modified_row in zip(baseline_rows["objective"], modified_rows["objective"], strict=True)
    ]
    statistical_spec = request["statisticalTest"]
    stats = _paired_statistics(
        paired_improvements,
        threshold=objective["minimumHeldOutImprovement"],
        alpha=statistical_spec["alpha"],
        seed=statistical_spec["seed"],
        resamples=statistical_spec["resamples"],
    )
    support = _statistics_supported(stats, observed_improvement=improvement, threshold=objective["minimumHeldOutImprovement"])
    if stats["sampleCount"] < 2:
        support_status = "unverified"
    else:
        support_status = "supported" if support else "not-supported"

    regression_results = []
    for item in request["heldOutRegressionSets"]:
        regression_results.append(
            _regression_row(
                item["name"],
                baseline_aggregates[f"regression:{item['name']}"],
                modified_aggregates[f"regression:{item['name']}"],
                item["direction"],
                item["maxWorsening"],
            )
        )
    regressions_passed = all(item["passed"] for item in regression_results)
    objective_passed = improvement > objective["minimumHeldOutImprovement"]
    return {
        "heldOut": {
            "baseline": baseline,
            "modified": modified,
            "orientedImprovement": improvement,
            "minimumHeldOutImprovement": objective["minimumHeldOutImprovement"],
            "objectivePassed": objective_passed,
            "pairedImprovements": paired_improvements,
            "statistics": stats,
        },
        "heldOutRegressionSets": regression_results,
        "statisticalSupport": {
            "status": support_status,
            **stats,
            "assumptions": [
                "The sign-flip permutation test assumes independent paired deltas with a sign-symmetric null around the configured threshold.",
                "The paired bootstrap percentile bound assumes evaluation examples are independent draws from the target population.",
                "This result is conditional on the supplied held-out examples and does not establish broad capability improvement.",
            ],
        },
        "accepted": objective_passed and regressions_passed and support,
        "regressionsPassed": regressions_passed,
    }


def run_autonomous_optimization(
    request: dict[str, Any],
    *,
    model_path: str,
    device_name: str = "cpu",
    cancel_event: Any = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Search a deterministic bounded GPT-2 candidate pool on development data.

    The original checkpoint is loaded afresh for every tested candidate. The
    independent held-out objective and regressions are evaluated only once,
    after the development search has selected a cumulative intervention stack.
    """
    started = time.monotonic()
    _require_cpu_device(device_name)
    if not isinstance(model_path, str) or not model_path:
        raise _fail("INVALID_REQUEST", "modelPath is required by the native optimizer.")
    budget = _budget(request if isinstance(request, dict) else {})
    check_limits = _make_limit_check(started, budget, cancel_event)
    check_limits()
    manifest = inspect_model(model_path, max_model_bytes=budget["maxModelBytes"])
    source_checkpoint = manifest["checkpointContent"]
    check_limits()
    model_type = manifest.get("architectureDetails", {}).get("modelType", manifest.get("architecture"))
    capabilities = capabilities_for_architecture(model_type)
    adapter = detect_adapter({"modelType": model_type})
    if manifest.get("architecture") != "gpt2" or not capabilities.baseline_inference or adapter is None or adapter.family_id != "gpt2":
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Autonomous optimization is verified for GPT-2 compatible models only.", architecture=manifest.get("architecture"))
    estimated_cpu = manifest["totalFileBytes"] * 3
    if estimated_cpu > budget["maxCpuBytes"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Estimated native model memory exceeds maxCpuBytes.", estimatedCpuBytes=estimated_cpu, maxCpuBytes=budget["maxCpuBytes"])
    parsed = _validate_request(request, manifest, budget)
    check_limits()
    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise _fail("BACKEND_UNAVAILABLE", "Native optimization needs the `alter-engine[native]` dependencies (PyTorch, Transformers, and Safetensors).") from exc
    model_dir = str(Path(model_path).expanduser())
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    except Exception as exc:
        raise _fail("MODEL_INVALID", "Could not load the local tokenizer with remote code disabled.", reason=str(exc)) from exc
    check_limits()
    device = torch.device("cpu")
    forward_passes = 0
    model_loads = 0

    def count_forward_pass() -> None:
        nonlocal forward_passes
        check_limits()
        if forward_passes >= budget["maxForwardPasses"]:
            raise _fail("MEMORY_BUDGET_EXCEEDED", "Optimizer exceeded maxForwardPasses.", maxForwardPasses=budget["maxForwardPasses"])
        forward_passes += 1

    def count_model_load() -> None:
        nonlocal model_loads
        check_limits()
        model_loads += 1

    candidates = parsed["candidates"]
    remaining = [{"candidateId": _candidate_id(candidate), "candidate": candidate} for candidate in candidates]
    selected_stack: list[dict[str, Any]] = []
    iterations: list[dict[str, Any]] = []
    development_rankings: list[dict[str, Any]] = []
    candidate_rejections: list[dict[str, Any]] = []
    warnings: list[str] = []
    if len(candidates) == parsed["searchSpace"]["maxCandidates"]:
        warnings.append("Candidate generation stops at searchSpace.maxCandidates; unenumerated model components were not evaluated.")
    if progress:
        progress({"stage": "development-search-start", "candidateCount": len(candidates), "maxIterations": parsed["maxIterations"], "forwardPasses": forward_passes})

    for iteration_index in range(parsed["maxIterations"]):
        check_limits()
        iteration_scores = []
        rejected_candidate_ids: set[str] = set()
        candidate_count = len(remaining)
        for candidate_index, item in enumerate(remaining, start=1):
            try:
                development, regression_checks = _evaluate_candidate(
                    item["candidate"],
                    selected_stack,
                    model_path=model_dir,
                    adapter=adapter,
                    tokenizer=tokenizer,
                    request=parsed,
                    budget=budget,
                    torch=torch,
                    device=device,
                    check_limits=check_limits,
                    count_model_load=count_model_load,
                    count_forward_pass=count_forward_pass,
                )
            except _CandidateRejected as exc:
                rejected_candidate_ids.add(item["candidateId"])
                candidate_rejections.append({
                    "iteration": iteration_index + 1,
                    "candidateId": item["candidateId"],
                    "candidate": item["candidate"],
                    "reason": {"code": exc.code, "message": exc.message},
                })
                if progress:
                    progress({
                        "stage": "development-candidate-rejected",
                        "iteration": iteration_index + 1,
                        "candidateId": item["candidateId"],
                        "candidateIndex": candidate_index,
                        "candidateCount": candidate_count,
                        "forwardPasses": forward_passes,
                        "reasonCode": exc.code,
                    })
                continue
            regressions_passed = all(row["passed"] for row in regression_checks)
            iteration_scores.append({
                "candidateId": item["candidateId"],
                "candidate": item["candidate"],
                "development": development,
                "developmentRegressionChecks": regression_checks,
                "regressionsPassed": regressions_passed,
            })
            if progress:
                progress({
                    "stage": "development-candidate-completed",
                    "iteration": iteration_index + 1,
                    "candidateId": item["candidateId"],
                    "candidateIndex": candidate_index,
                    "candidateCount": candidate_count,
                    "forwardPasses": forward_passes,
                })
        if rejected_candidate_ids:
            remaining = [item for item in remaining if item["candidateId"] not in rejected_candidate_ids]
        iteration_scores.sort(
            key=lambda row: (
                not row["regressionsPassed"],
                -row["development"]["orientedImprovement"],
                row["candidateId"],
            )
        )
        selection = next(
            (
                row
                for row in iteration_scores
                if row["regressionsPassed"] and row["development"]["orientedImprovement"] > 0
            ),
            None,
        )
        for rank, row in enumerate(iteration_scores, start=1):
            if selection is row:
                reason = "selected-for-next-iteration"
            elif not row["regressionsPassed"]:
                reason = "development-regression-limit"
            elif row["development"]["orientedImprovement"] <= 0:
                reason = "non-positive-development-improvement"
            else:
                reason = "lower-development-rank"
            development_rankings.append({
                "iteration": iteration_index + 1,
                "candidateId": row["candidateId"],
                "candidate": row["candidate"],
                "development": row["development"],
                "developmentRegressionChecks": row["developmentRegressionChecks"],
                "rank": rank,
                "selected": selection is row,
                "decisionReasonCode": reason,
            })
        if selection is None:
            break
        iterations.append({
            "iteration": iteration_index + 1,
            "candidateId": selection["candidateId"],
            "candidate": selection["candidate"],
            "development": selection["development"],
            "developmentRegressionChecks": selection["developmentRegressionChecks"],
            "decision": "accepted",
            "rejectionReason": None,
            "selected": True,
        })
        selected_stack.append(selection["candidate"])
        remaining = [item for item in remaining if item["candidateId"] != selection["candidateId"]]
        if not remaining:
            break

    dataset_provenance = {
        "development": parsed["developmentDataset"],
        "developmentRegressionSets": [
            {"name": item["name"], "dataset": item["dataset"]}
            for item in parsed["developmentRegressionSets"]
        ],
        "heldOut": parsed["heldOutDataset"],
        "heldOutRegressionSets": [
            {"name": item["name"], "dataset": item["dataset"]}
            for item in parsed["heldOutRegressionSets"]
        ],
    }

    if not selected_stack:
        statistical_spec = parsed["statisticalTest"]
        statistics = {
            "method": "paired-sign-flip-permutation+paired-bootstrap-percentile",
            "alpha": statistical_spec["alpha"],
            "seed": statistical_spec["seed"],
            "resamples": statistical_spec["resamples"],
            "sampleCount": 0,
            "pValue": None,
            "oneSidedLowerConfidenceBound": None,
        }
        result = {
            "schemaVersion": str(request.get("schemaVersion", "1.0")),
            "operation": "autonomous-optimization",
            "optimizationId": request.get("optimizationId") or str(uuid.uuid4()),
            "modelId": request.get("modelId") or manifest["modelId"],
            "sourceCheckpoint": source_checkpoint,
            "backend": "pytorch-cpu",
            "status": "no-candidate",
            "objective": parsed["objective"],
            "iterations": iterations,
            "developmentRankings": development_rankings,
            "candidateRejections": candidate_rejections,
            "proposedInterventions": [],
            "acceptedInterventions": [],
            "heldOut": None,
            "heldOutRegressionSets": [],
            "statisticalSupport": {
                "status": "unverified",
                **statistics,
                "assumptions": [
                    "No final held-out evaluation was run because development search selected no candidate.",
                    "Dataset provenance source and split labels are caller-attested; distinct hashes and row keys do not establish independent provenance.",
                ],
            },
            "datasetProvenance": dataset_provenance,
            "checkpointMutation": {"occurred": False, "originalPreserved": True, "artifactKind": "runtime-intervention-config"},
            "resourceUsage": {
                "forwardPasses": forward_passes,
                "modelLoads": model_loads,
                "elapsedMs": round((time.monotonic() - started) * 1000, 3),
            },
            "warnings": warnings + ["Development search selected no candidate; the reserved held-out datasets were not evaluated."],
            "limitations": [
                "The optimizer currently searches only explicitly supported GPT-2-compatible local Safetensors checkpoints and intervention methods.",
                "The result is a runtime intervention configuration; this operation does not export or modify checkpoint weights.",
                "Dataset provenance source and split identity are caller-attested. Matching JCS hashes verify the supplied EvaluationSpec bytes, while disjoint row keys do not prove source-data independence.",
                "maxOperationMs is checked between native operations; it cannot interrupt a model or tokenizer load already in progress.",
            ],
        }
        check_limits()
        result["resourceUsage"]["elapsedMs"] = round((time.monotonic() - started) * 1000, 3)
        return result

    # One original-model load performs baseline and modified checks for the
    # final cumulative stack. No held-out example is used by the search loop.
    if progress:
        progress({"stage": "held-out-gate-start", "forwardPasses": forward_passes, "selectedInterventions": len(selected_stack)})
    count_model_load()
    final_model = adapter.load_local(model_dir, device="cpu", max_model_bytes=budget["maxModelBytes"])
    final_model.to(device)
    final_model.eval()
    held_out_evaluations = [("objective", parsed["heldOut"])] + [
        (f"regression:{item['name']}", item["evaluation"])
        for item in parsed["heldOutRegressionSets"]
    ]
    prepared_held_out = [(name, _prepare_evaluation(evaluation, tokenizer, final_model, budget, check_limits)) for name, evaluation in held_out_evaluations]
    baseline_aggregates, baseline_rows = _evaluate_collection(
        prepared_held_out,
        model=final_model,
        tokenizer=tokenizer,
        torch=torch,
        device=device,
        check_limits=check_limits,
        count_forward_pass=count_forward_pass,
    )
    final_handles: list[Any] = []
    try:
        final_handles = _install_stack(final_model, selected_stack, torch, adapter)
        modified_aggregates, modified_rows = _evaluate_collection(
            prepared_held_out,
            model=final_model,
            tokenizer=tokenizer,
            torch=torch,
            device=device,
            check_limits=check_limits,
            count_forward_pass=count_forward_pass,
        )
    finally:
        _remove_handles(final_handles)

    gate = _final_gate(parsed, baseline_aggregates, modified_aggregates, baseline_rows, modified_rows)
    if progress:
        progress({"stage": "held-out-gate-completed", "forwardPasses": forward_passes, "accepted": gate["accepted"]})
    if gate["accepted"]:
        status = "accepted"
        accepted = list(selected_stack)
    elif not selected_stack:
        status = "no-candidate"
        accepted = []
    else:
        status = "rejected"
        accepted = []
        if not gate["heldOut"]["objectivePassed"]:
            warnings.append("The final cumulative intervention stack did not clear the held-out objective threshold; the complete stack was rejected.")
        if not gate["regressionsPassed"]:
            warnings.append("At least one held-out regression set exceeded its configured limit; the complete stack was rejected.")
        if gate["statisticalSupport"]["status"] != "supported":
            warnings.append("The final held-out paired test and confidence bound did not establish the configured improvement; the complete stack was rejected.")

    result = {
        "schemaVersion": str(request.get("schemaVersion", "1.0")),
        "operation": "autonomous-optimization",
        "optimizationId": request.get("optimizationId") or str(uuid.uuid4()),
        "modelId": request.get("modelId") or manifest["modelId"],
        "sourceCheckpoint": source_checkpoint,
        "backend": "pytorch-cpu",
        "status": status,
        "objective": parsed["objective"],
        "iterations": iterations,
        "developmentRankings": development_rankings,
        "candidateRejections": candidate_rejections,
        "proposedInterventions": list(selected_stack),
        "acceptedInterventions": accepted,
        "heldOut": gate["heldOut"],
        "heldOutRegressionSets": gate["heldOutRegressionSets"],
        "statisticalSupport": gate["statisticalSupport"],
        "datasetProvenance": dataset_provenance,
        "checkpointMutation": {
            "occurred": False,
            "originalPreserved": True,
            "artifactKind": "runtime-intervention-config",
        },
        "resourceUsage": {
            "forwardPasses": forward_passes,
            "modelLoads": model_loads,
            "elapsedMs": round((time.monotonic() - started) * 1000, 3),
        },
        "warnings": warnings,
        "limitations": [
            "The optimizer currently searches only explicitly supported GPT-2-compatible local Safetensors checkpoints and intervention methods.",
            "The result is a runtime intervention configuration; this operation does not export or modify checkpoint weights.",
            "Every candidate is evaluated against the current development stack after reloading the original checkpoint; only the final cumulative stack is evaluated on held-out data.",
            "The sign-flip permutation test assumes independent paired deltas with a sign-symmetric null; the bootstrap bound assumes independent examples. Neither assumption is established by the engine.",
            "Dataset provenance source and split identity are caller-attested. Matching JCS hashes verify the supplied EvaluationSpec bytes, while disjoint row keys do not prove source-data independence.",
            "Results are conditional on the supplied evaluation sets. Randomly initialized test fixtures cannot establish a real pretrained model improvement.",
            "maxOperationMs is checked between native operations; it cannot interrupt a model or tokenizer load already in progress.",
        ],
    }
    check_limits()
    result["resourceUsage"]["elapsedMs"] = round((time.monotonic() - started) * 1000, 3)
    return result
