from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from .errors import EngineError
from .experiments import DEFAULT_BUDGET, _install_intervention
from .family_adapters import detect_adapter
from .safetensors import inspect_model

_EXPORT_TOLERANCE = 1e-5
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_SAFE_EXPORT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_DESTINATION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HISTORY_SUFFIX = ".alter-history.v1.json"
_MAX_HISTORY_INPUT_BYTES = 4 * 1024 * 1024


def _fail(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


def _validate_intervention(spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict) or not isinstance(spec.get("kind"), str):
        raise _fail("INVALID_REQUEST", "Accepted optimizer interventions must be objects with a supported kind.")
    kind = spec["kind"]
    required = {
        "mlp-channel-ablation": {"kind", "layer", "neuron"},
        "attention-head-ablation": {"kind", "layer", "head"},
        "layer-contribution-ablation": {"kind", "layer", "component"},
        "activation-scaling": {"kind", "layer", "component", "scale"},
    }.get(kind)
    if required is None:
        raise _fail(
            "OPERATION_UNSUPPORTED",
            "Checkpoint export cannot exactly represent this optimizer intervention.",
            kind=kind,
        )
    if set(spec) != required:
        raise _fail("INVALID_REQUEST", "Checkpoint export requires the exact global GPT-2 intervention fields.", kind=kind)
    if type(spec.get("layer")) is not int or spec["layer"] < 0:
        raise _fail("INVALID_REQUEST", "Checkpoint export intervention layer must be a non-negative integer.", kind=kind)
    if kind == "mlp-channel-ablation" and (type(spec["neuron"]) is not int or spec["neuron"] < 0):
        raise _fail("INVALID_REQUEST", "MLP channel export requires a non-negative neuron index.")
    if kind == "attention-head-ablation" and (type(spec["head"]) is not int or spec["head"] < 0):
        raise _fail("INVALID_REQUEST", "Attention head export requires a non-negative head index.")
    if kind in {"layer-contribution-ablation", "activation-scaling"} and spec["component"] not in {"attn", "mlp"}:
        raise _fail("INVALID_REQUEST", "Component export requires attn or mlp.", kind=kind)
    if kind == "activation-scaling":
        scale = spec["scale"]
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or abs(scale) > 100:
            raise _fail("INVALID_REQUEST", "Activation scale must be finite and between -100 and 100.")
    return dict(spec)


def _component_projection(adapter: Any, model: Any, layer: int, component: str) -> Any:
    target = "attention" if component == "attn" else "mlp"
    module = adapter.intervention_module(model, layer, target)
    projection = getattr(module, "c_proj", None)
    if projection is None or getattr(projection, "weight", None) is None:
        raise _fail("OPERATION_UNSUPPORTED", "GPT-2 component does not expose the verified c_proj tensor.", layer=layer, component=component)
    return projection


def _apply_exact_weight_transforms(model: Any, adapter: Any, interventions: list[dict[str, Any]], torch: Any) -> None:
    with torch.no_grad():
        for spec in interventions:
            kind = spec["kind"]
            layer = spec["layer"]
            if kind == "mlp-channel-ablation":
                adapter.intervention_module(model, layer, "mlp_channel")
                projection = _component_projection(adapter, model, layer, "mlp")
                weight = projection.weight
                neuron = spec["neuron"]
                if weight.ndim != 2 or neuron >= weight.shape[0]:
                    raise _fail("INVALID_REQUEST", "MLP channel is outside the c_proj input dimension.", layer=layer, neuron=neuron)
                # GPT-2 Conv1D stores [input, output]; the hook zeros the
                # matching c_fc activation, which contributes only through
                # this c_proj input row.
                weight[neuron, :].zero_()
            elif kind == "attention-head-ablation":
                attention = adapter.intervention_module(model, layer, "attention")
                if getattr(attention, "c_attn", None) is None:
                    raise _fail("OPERATION_UNSUPPORTED", "GPT-2 fused q/k/v projection is unavailable.", layer=layer)
                config = model.config
                hidden = getattr(config, "n_embd", None)
                heads = getattr(config, "n_head", None)
                if type(hidden) is not int or type(heads) is not int or heads < 1 or hidden % heads:
                    raise _fail("MODEL_INVALID", "GPT-2 attention dimensions are invalid for head export.")
                projection = _component_projection(adapter, model, layer, "attn")
                weight = projection.weight
                head = spec["head"]
                width = hidden // heads
                start = head * width
                end = start + width
                if head >= heads or weight.ndim != 2 or weight.shape[0] != hidden:
                    raise _fail("INVALID_REQUEST", "Attention head is outside the c_proj input dimension.", layer=layer, head=head)
                # The intervention zeros the fused V slice for one head;
                # the corresponding concatenated context rows feed c_proj.
                weight[start:end, :].zero_()
            elif kind == "layer-contribution-ablation":
                projection = _component_projection(adapter, model, layer, spec["component"])
                projection.weight.zero_()
                if projection.bias is not None:
                    projection.bias.zero_()
            else:
                projection = _component_projection(adapter, model, layer, spec["component"])
                scale = float(spec["scale"])
                projection.weight.mul_(scale)
                if projection.bias is not None:
                    projection.bias.mul_(scale)


def _validate_result(result: Any, model_id: str, source_checkpoint: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(result, dict) or result.get("schemaVersion") != "1.0" or result.get("operation") != "autonomous-optimization":
        raise _fail("INVALID_REQUEST", "Checkpoint export requires a v1 autonomous-optimization result.")
    if result.get("status") != "accepted":
        raise _fail("OPERATION_UNSUPPORTED", "Only an accepted optimizer result can be exported as a checkpoint.", status=result.get("status"))
    if result.get("backend") != "pytorch-cpu" or result.get("modelId") != model_id:
        raise _fail("MODEL_INVALID", "Optimizer result backend or modelId does not match the inspected GPT-2 checkpoint.")
    if result.get("sourceCheckpoint") != source_checkpoint:
        raise _fail("MODEL_INVALID", "Checkpoint content does not match the bytes used by the accepted optimization result.")
    support = result.get("statisticalSupport")
    mutation = result.get("checkpointMutation")
    if not isinstance(support, dict) or support.get("status") != "supported":
        raise _fail("INVALID_REQUEST", "Checkpoint export requires an accepted result with supported held-out statistics.")
    if not isinstance(mutation, dict) or mutation.get("occurred") is not False or mutation.get("originalPreserved") is not True:
        raise _fail("INVALID_REQUEST", "Optimizer result does not certify preservation of the source checkpoint.")
    interventions = result.get("acceptedInterventions")
    if not isinstance(interventions, list) or not interventions:
        raise _fail("INVALID_REQUEST", "Accepted optimizer result has no intervention stack to export.")
    if result.get("proposedInterventions") != interventions:
        raise _fail("INVALID_REQUEST", "Accepted optimizer result must export exactly its proposed intervention stack.")
    return [_validate_intervention(item) for item in interventions]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON number {value}")


def _raw_input_hash(raw: Any, expected: dict[str, Any], label: str) -> str:
    if not isinstance(raw, bytes) or len(raw) > _MAX_HISTORY_INPUT_BYTES:
        raise _fail("INVALID_REQUEST", f"Checkpoint export {label} JSON bytes are invalid or exceed the 4 MiB limit.")
    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise _fail("INVALID_REQUEST", f"Checkpoint export {label} JSON bytes are invalid.", reason=str(exc)) from exc
    if parsed != expected:
        raise _fail("INVALID_REQUEST", f"Checkpoint export {label} JSON bytes do not match the parsed object.")
    return hashlib.sha256(raw).hexdigest()


def _validate_request_binding(request: Any, result: dict[str, Any]) -> None:
    """Bind exact request bytes to the accepted result's identity and provenance."""
    if not isinstance(request, dict) or request.get("schemaVersion") != "1.0":
        raise _fail("INVALID_REQUEST", "Checkpoint export requires the original v1 OptimizationRequest object.")
    for field in ("optimizationId", "modelId"):
        requested = request.get(field)
        if requested is not None and requested != result.get(field):
            raise _fail("INVALID_REQUEST", f"Optimization request {field} does not match the accepted result.", field=field)
    if request.get("objective") != result.get("objective"):
        raise _fail("INVALID_REQUEST", "Optimization request objective does not match the accepted result.")

    def dataset(value: Any, label: str) -> Any:
        if not isinstance(value, dict) or not isinstance(value.get("dataset"), dict):
            raise _fail("INVALID_REQUEST", f"Optimization request {label} dataset is missing.")
        return value["dataset"]

    development_regressions = request.get("developmentRegressionSets")
    held_out_regressions = request.get("heldOutRegressionSets")
    if not isinstance(development_regressions, list) or not isinstance(held_out_regressions, list):
        raise _fail("INVALID_REQUEST", "Optimization request regression sets are invalid.")
    def regression_datasets(values: list[Any], label: str) -> list[dict[str, Any]]:
        output = []
        for item in values:
            if not isinstance(item, dict) or not isinstance(item.get("evaluation"), dict):
                raise _fail("INVALID_REQUEST", f"Optimization request {label} entries are invalid.")
            output.append({"name": item.get("name"), "dataset": dataset(item["evaluation"], label)})
        return output

    provenance = {
        "development": dataset(request.get("development"), "development"),
        "developmentRegressionSets": regression_datasets(development_regressions, "development regression"),
        "heldOut": dataset(request.get("heldOut"), "heldOut"),
        "heldOutRegressionSets": regression_datasets(held_out_regressions, "heldOut regression"),
    }
    if result.get("datasetProvenance") != provenance:
        raise _fail("INVALID_REQUEST", "Optimization request dataset provenance does not match the accepted result.")


def _finite_measurement(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _fail("INVALID_REQUEST", f"Accepted optimizer result {label} must be finite.")
    return float(value)


def _evaluation_summary(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("metric"), str) or type(value.get("exampleCount")) is not int or value["exampleCount"] <= 0:
        raise _fail("INVALID_REQUEST", f"Accepted optimizer result {label} summary is invalid.")
    return {
        "metric": value["metric"],
        "value": _finite_measurement(value.get("value"), f"{label}.value"),
        "exampleCount": value["exampleCount"],
    }


def _history_modifications(
    request: dict[str, Any],
    result: dict[str, Any],
    prefix_checkpoints: list[dict[str, Any]],
    *,
    request_sha256: str,
    result_sha256: str,
    source_sha256: str,
) -> list[dict[str, Any]]:
    interventions = result["acceptedInterventions"]
    iterations = result.get("iterations")
    if not isinstance(iterations, list) or len(iterations) != len(interventions) or len(prefix_checkpoints) != len(interventions):
        raise _fail("INVALID_REQUEST", "Accepted result iterations do not match the intervention stack being exported.")
    regression_specs = request.get("heldOutRegressionSets")
    regression_results = result.get("heldOutRegressionSets")
    if not isinstance(regression_specs, list):
        raise _fail("INVALID_REQUEST", "Optimization request held-out regression sets are invalid.")
    objective_spec = result.get("objective")
    held_out = result.get("heldOut")
    support = result.get("statisticalSupport")
    if not isinstance(objective_spec, dict) or not isinstance(held_out, dict) or not isinstance(support, dict) or not isinstance(regression_results, list):
        raise _fail("INVALID_REQUEST", "Accepted optimizer result is missing the final held-out gate.")
    if len(regression_results) != len(regression_specs):
        raise _fail("INVALID_REQUEST", "Accepted optimizer result held-out regressions do not match the optimization request.")
    objective_baseline = _evaluation_summary(held_out.get("baseline"), "heldOut.baseline")
    objective_modified = _evaluation_summary(held_out.get("modified"), "heldOut.modified")
    held_out_improvement = _finite_measurement(held_out.get("orientedImprovement"), "heldOut.orientedImprovement")
    held_out_threshold = _finite_measurement(held_out.get("minimumHeldOutImprovement"), "heldOut.minimumHeldOutImprovement")
    if held_out.get("objectivePassed") is not True or result.get("heldOutRegressionSets") is None or support.get("status") != "supported":
        raise _fail("INVALID_REQUEST", "Accepted optimizer result does not certify a successful held-out gate.")
    support_p = _finite_measurement(support.get("pValue"), "statisticalSupport.pValue")
    support_lower = _finite_measurement(support.get("oneSidedLowerConfidenceBound"), "statisticalSupport.oneSidedLowerConfidenceBound")
    held_out_regressions = result.get("heldOutRegressionSets")
    if not isinstance(held_out_regressions, list) or not held_out_regressions or any(not isinstance(item, dict) or item.get("passed") is not True for item in held_out_regressions):
        raise _fail("INVALID_REQUEST", "Accepted optimizer result does not certify that all held-out regression limits passed.")
    alpha = _finite_measurement(support.get("alpha"), "statisticalSupport.alpha")
    if held_out_improvement <= held_out_threshold or support_p > alpha or support_lower <= held_out_threshold:
        raise _fail("INVALID_REQUEST", "Accepted optimizer result held-out evidence does not clear its configured threshold.")
    regression_records = []
    for spec, measurement in zip(regression_specs, regression_results, strict=True):
        if not isinstance(spec, dict) or not isinstance(measurement, dict) or measurement.get("name") != spec.get("name"):
            raise _fail("INVALID_REQUEST", "Held-out regression evidence does not match the optimization request.")
        evaluation_set = spec.get("evaluation")
        evaluation = evaluation_set.get("evaluation") if isinstance(evaluation_set, dict) else None
        if not isinstance(evaluation, dict) or not isinstance(evaluation.get("metric"), str):
            raise _fail("INVALID_REQUEST", "Optimization request held-out regression metric is missing.")
        regression_records.append({
            "name": spec["name"],
            "metric": evaluation["metric"],
            "direction": spec["direction"],
            "baseline": _evaluation_summary(measurement.get("baseline"), "heldOutRegression.baseline"),
            "modified": _evaluation_summary(measurement.get("modified"), "heldOutRegression.modified"),
            "orientedWorsening": _finite_measurement(measurement.get("orientedWorsening"), "heldOutRegression.orientedWorsening"),
            "maxWorsening": _finite_measurement(measurement.get("maxWorsening"), "heldOutRegression.maxWorsening"),
            "passed": measurement.get("passed") is True,
        })
    if not regression_records or any(item["passed"] is not True for item in regression_records):
        raise _fail("INVALID_REQUEST", "Accepted optimizer result does not certify that all held-out regression limits passed.")

    records = []
    parent_sha256 = source_sha256
    for sequence, (intervention, iteration, checkpoint) in enumerate(zip(interventions, iterations, prefix_checkpoints, strict=True), start=1):
        if not isinstance(iteration, dict) or iteration.get("candidate") != intervention or iteration.get("decision") != "accepted" or iteration.get("selected") is not True:
            raise _fail("INVALID_REQUEST", "Accepted optimizer result iteration order does not match its intervention stack.", sequence=sequence)
        checkpoint_sha256 = checkpoint.get("sha256") if isinstance(checkpoint, dict) else None
        if not isinstance(checkpoint_sha256, str) or not _SHA256_PATTERN.fullmatch(checkpoint_sha256):
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Serialized intermediate checkpoint does not have a valid content hash.", sequence=sequence)
        canonical_operation = _canonical_json(intervention)
        modification_digest = hashlib.sha256(
            request_sha256.encode("ascii") + b"\n" + result_sha256.encode("ascii") + b"\n" + str(sequence).encode("ascii") + b"\n" + canonical_operation
        ).hexdigest()
        records.append({
            "modificationId": f"mod-{modification_digest}",
            "sequence": sequence,
            "parentCheckpointSha256": parent_sha256,
            "resultCheckpointSha256": checkpoint_sha256,
            "method": {"kind": "gpt2-exact-weight-transform", "configuration": dict(intervention)},
            "evaluation": {
                "scope": "held-out",
                "objective": {
                    "metric": objective_spec["metric"],
                    "direction": objective_spec["direction"],
                    "baseline": objective_baseline,
                    "modified": objective_modified,
                    "orientedImprovement": held_out_improvement,
                    "minimumImprovement": held_out_threshold,
                    "passed": True,
                },
                "regressionSets": [dict(item) for item in regression_records],
            },
            "decision": {
                "status": "accepted",
                "reason": (
                    "Selected on development and included in the cumulative stack that passed the final held-out gate; "
                    f"final held-out improvement {held_out_improvement:.8g} exceeded {held_out_threshold:.8g}, "
                    f"paired p={support_p:.8g}, lower bound={support_lower:.8g}."
                ),
            },
            "reproducibility": {
                "optimizationId": result["optimizationId"],
                "requestSha256": request_sha256,
                "resultSha256": result_sha256,
            },
            "reversal": {"strategy": "replay-from-source", "sourceCheckpointSha256": source_sha256},
        })
        parent_sha256 = checkpoint_sha256
    return records


def _probe_input(tokenizer: Any, model: Any, torch: Any) -> Any:
    encoded = tokenizer("Alter checkpoint parity", return_tensors="pt", add_special_tokens=False)
    input_ids = encoded.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise _fail("MODEL_INVALID", "Local tokenizer could not encode the bounded checkpoint parity probe.")
    context_limit = getattr(model.config, "n_positions", getattr(model.config, "max_position_embeddings", None))
    if input_ids.shape[1] > min(32, context_limit if isinstance(context_limit, int) else 32):
        input_ids = input_ids[:, :32]
    return input_ids


def _logits(model: Any, input_ids: Any, torch: Any) -> Any:
    with torch.inference_mode():
        value = model(input_ids=input_ids).logits[:, -1, :].float().cpu()
    if not torch.isfinite(value).all().item():
        raise _fail("CHECKPOINT_EXPORT_FAILED", "Export parity probe produced non-finite logits.")
    return value


def export_optimized_checkpoint(
    model_path: str,
    result: dict[str, Any],
    destination: str,
    *,
    device_name: str = "cpu",
    optimization_request: dict[str, Any] | None = None,
    request_bytes: bytes | None = None,
    result_bytes: bytes | None = None,
    export_id: str | None = None,
) -> dict[str, Any]:
    """Write, reload, and record a reversible GPT-2 checkpoint history."""
    if device_name != "cpu":
        raise _fail("BACKEND_UNAVAILABLE", "Native checkpoint export is CPU-only; CUDA, MPS, and MLX are disabled.", device=device_name)
    if not isinstance(model_path, str) or not model_path or not isinstance(destination, str) or not destination:
        raise _fail("INVALID_REQUEST", "A local model path and new checkpoint destination are required.")
    if not isinstance(optimization_request, dict):
        raise _fail("INVALID_REQUEST", "Checkpoint export requires the original OptimizationRequest object.")
    request_sha256 = _raw_input_hash(request_bytes, optimization_request, "request")
    result_sha256 = _raw_input_hash(result_bytes, result, "result")
    source_path = Path(model_path).expanduser().resolve()
    if not source_path.is_dir():
        raise _fail("INVALID_REQUEST", "Checkpoint export requires a local model directory with tokenizer files.")
    raw_destination = Path(destination).expanduser()
    if raw_destination.exists() or raw_destination.is_symlink():
        raise _fail("INVALID_REQUEST", "Checkpoint destination already exists; choose a new path.")
    destination_path = raw_destination.resolve()
    destination_name = destination_path.name
    if not _SAFE_DESTINATION_NAME_PATTERN.fullmatch(destination_name) or destination_name in {".", ".."}:
        raise _fail("INVALID_REQUEST", "Checkpoint destination basename must use 1 to 128 safe ASCII letters, digits, dots, underscores, or hyphens.")
    if destination_path == source_path or destination_path.is_relative_to(source_path):
        raise _fail("INVALID_REQUEST", "Checkpoint destination must be outside the source model directory.")
    history_path = destination_path.parent / f"{destination_name}{_HISTORY_SUFFIX}"
    if history_path.exists() or history_path.is_symlink():
        raise _fail("INVALID_REQUEST", "Checkpoint history sidecar already exists; choose a new destination basename.")

    manifest = inspect_model(str(source_path), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
    model_type = manifest.get("architectureDetails", {}).get("modelType", manifest.get("architecture"))
    adapter = detect_adapter({"modelType": model_type})
    if manifest.get("architecture") != "gpt2" or adapter is None or adapter.family_id != "gpt2":
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Exact optimizer checkpoint export is currently verified for GPT-2-compatible models only.", architecture=manifest.get("architecture"))
    if manifest["totalFileBytes"] * 3 > DEFAULT_BUDGET["maxCpuBytes"]:
        raise _fail("MEMORY_BUDGET_EXCEEDED", "Estimated checkpoint export memory exceeds the native CPU budget.")
    source_checkpoint = manifest["checkpointContent"]
    _validate_request_binding(optimization_request, result)
    interventions = _validate_result(result, manifest["modelId"], source_checkpoint)
    if len(interventions) > 8:
        raise _fail("INVALID_REQUEST", "Checkpoint export history exceeds the 8-step optimizer limit.")
    if result.get("iterations") is None or len(result["iterations"]) != len(interventions):
        raise _fail("INVALID_REQUEST", "Accepted optimizer result does not contain one selected iteration per intervention.")
    if export_id is not None and (not isinstance(export_id, str) or not _SAFE_EXPORT_ID_PATTERN.fullmatch(export_id)):
        raise _fail("INVALID_REQUEST", "exportId must be a safe 1 to 128 character identifier.")
    export_id = export_id or f"export-{hashlib.sha256((request_sha256 + chr(10) + result_sha256 + chr(10) + destination_name).encode('utf-8')).hexdigest()}"

    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise _fail("BACKEND_UNAVAILABLE", "Checkpoint export needs the `alter-engine[native]` dependencies.") from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(source_path), local_files_only=True, trust_remote_code=False)
        source_model = adapter.load_local(str(source_path), device="cpu", max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
    except EngineError:
        raise
    except Exception as exc:
        raise _fail("MODEL_INVALID", "Could not load local GPT-2 model and tokenizer for checkpoint export.", reason=str(exc)) from exc
    source_model.eval()
    input_ids = _probe_input(tokenizer, source_model, torch)
    source_handles: list[Any] = []
    try:
        for intervention in interventions:
            source_handles.extend(_install_intervention(source_model, intervention, torch, adapter))
        expected_logits = _logits(source_model, input_ids, torch)
    finally:
        for handle in reversed(source_handles):
            handle.remove()

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination_path.name}.alter-export-", dir=destination_path.parent) as temporary:
        temporary_root = Path(temporary)
        staging = temporary_root / "checkpoint"
        prefix_checkpoints = []
        for sequence, intervention in enumerate(interventions, start=1):
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir()
            _apply_exact_weight_transforms(source_model, adapter, [intervention], torch)
            try:
                source_model.save_pretrained(str(staging), safe_serialization=True)
                tokenizer.save_pretrained(str(staging))
            except Exception as exc:
                raise _fail("CHECKPOINT_EXPORT_FAILED", "Could not serialize a local Safetensors checkpoint and tokenizer.", sequence=sequence, reason=str(exc)) from exc
            prefix_manifest = inspect_model(str(staging), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
            if prefix_manifest.get("architecture") != "gpt2":
                raise _fail("CHECKPOINT_EXPORT_FAILED", "Serialized intermediate checkpoint did not retain the GPT-2 architecture.", sequence=sequence)
            prefix_checkpoints.append(prefix_manifest["checkpointContent"])
        staged_files = sorted(staging.iterdir(), key=lambda item: item.name)
        if any(item.is_symlink() or not item.is_file() for item in staged_files):
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Checkpoint exporter produced a non-file or symbolic-link output.")
        required = {"config.json", "tokenizer_config.json"}
        if not required.issubset({item.name for item in staged_files}):
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Exported checkpoint is missing required model or tokenizer configuration files.")
        if not any(item.name == "tokenizer.json" or item.name in {"vocab.json", "vocab.txt", "spiece.model", "sentencepiece.bpe.model"} for item in staged_files):
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Exported checkpoint is missing local tokenizer vocabulary files.")
        staged_manifest = inspect_model(str(staging), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
        if staged_manifest.get("architecture") != "gpt2":
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Serialized checkpoint did not retain the GPT-2 architecture.")
        output_checkpoint = staged_manifest["checkpointContent"]
        if not prefix_checkpoints or prefix_checkpoints[-1] != output_checkpoint:
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Final checkpoint bytes do not match the last history step.")
        source_sha256 = source_checkpoint["sha256"]
        modifications = _history_modifications(
            optimization_request,
            result,
            prefix_checkpoints,
            request_sha256=request_sha256,
            result_sha256=result_sha256,
            source_sha256=source_sha256,
        )
        history = {
            "schemaVersion": "1.0",
            "historyId": f"{export_id}:history:v1",
            "modelId": result["modelId"],
            "sourceCheckpoint": source_checkpoint,
            "currentCheckpoint": output_checkpoint,
            "modifications": modifications,
        }
        export_result = {
            "schemaVersion": "1.0",
            "exportId": export_id,
            "modelId": result["modelId"],
            "optimizationId": result["optimizationId"],
            "sourceCheckpointSha256": source_sha256,
            "outputCheckpoint": output_checkpoint,
            "executionVerified": True,
            "maxAbsLogitDifference": None,
            "absoluteTolerance": _EXPORT_TOLERANCE,
            "history": history,
        }
        try:
            exported_tokenizer = AutoTokenizer.from_pretrained(str(staging), local_files_only=True, trust_remote_code=False)
            exported_model = adapter.load_local(str(staging), device="cpu", max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
            exported_model.eval()
            exported_input_ids = _probe_input(exported_tokenizer, exported_model, torch)
            if not torch.equal(input_ids, exported_input_ids):
                raise _fail("CHECKPOINT_EXPORT_FAILED", "Exported tokenizer does not reproduce the local parity probe token IDs.")
            actual_logits = _logits(exported_model, exported_input_ids, torch)
        except EngineError:
            raise
        except Exception as exc:
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Serialized local checkpoint could not be reloaded and executed.", reason=str(exc)) from exc
        max_abs_difference = float(torch.max(torch.abs(expected_logits - actual_logits)).item())
        if not torch.allclose(expected_logits, actual_logits, atol=_EXPORT_TOLERANCE, rtol=_EXPORT_TOLERANCE):
            raise _fail(
                "CHECKPOINT_EXPORT_FAILED",
                "Serialized checkpoint does not match the accepted runtime intervention stack within tolerance.",
                maxAbsLogitDifference=max_abs_difference,
                absoluteTolerance=_EXPORT_TOLERANCE,
            )
        export_result["maxAbsLogitDifference"] = max_abs_difference
        history_path_staging = temporary_root / f"{destination_name}{_HISTORY_SUFFIX}"
        try:
            with history_path_staging.open("xb") as history_file:
                history_file.write((json.dumps(history, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
                history_file.flush()
                os.fsync(history_file.fileno())
        except OSError as exc:
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Could not stage the checkpoint history sidecar.", reason=str(exc)) from exc

        created: list[tuple[Path, int, int]] = []
        destination_created = False
        try:
            # mkdir is exclusive and therefore refuses an existing path even
            # if another process created it during serialization.
            destination_path.mkdir()
            destination_created = True
            for source_file in staged_files:
                target_file = destination_path / source_file.name
                os.link(source_file, target_file)
                metadata = target_file.stat()
                created.append((target_file, metadata.st_dev, metadata.st_ino))
            os.link(history_path_staging, history_path)
            history_metadata = history_path.stat()
            created.append((history_path, history_metadata.st_dev, history_metadata.st_ino))
        except OSError as exc:
            for target_file, device, inode in reversed(created):
                try:
                    metadata = target_file.lstat()
                    if metadata.st_dev == device and metadata.st_ino == inode:
                        target_file.unlink()
                except OSError:
                    pass
            if destination_created:
                try:
                    destination_path.rmdir()
                except OSError:
                    pass
            raise _fail("CHECKPOINT_EXPORT_FAILED", "Could not publish the new checkpoint without replacing an existing destination.", reason=str(exc)) from exc

    return export_result


def _read_restore_history(history_path: Path) -> dict[str, Any]:
    if history_path.is_symlink() or not history_path.is_file():
        raise _fail("INVALID_REQUEST", "The optimized checkpoint must have a regular adjacent Alter history sidecar.")
    try:
        size = history_path.stat().st_size
        if size > _MAX_HISTORY_INPUT_BYTES:
            raise _fail("INVALID_REQUEST", "Checkpoint history sidecar exceeds the 4 MiB restore limit.")
        raw = history_path.read_bytes()
        if len(raw) != size:
            raise _fail("INVALID_REQUEST", "Checkpoint history changed while it was being read.")
        history = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_json_constant)
    except EngineError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise _fail("INVALID_REQUEST", "Checkpoint history sidecar is not valid UTF-8 JSON.", reason=str(exc)) from exc
    if not isinstance(history, dict):
        raise _fail("INVALID_REQUEST", "Checkpoint history sidecar must contain an object.")
    return history


def _validate_restore_history(
    history: dict[str, Any],
    *,
    model_id: str,
    source_checkpoint: dict[str, Any],
    current_checkpoint: dict[str, Any],
) -> str:
    if history.get("schemaVersion") != "1.0" or not isinstance(history.get("historyId"), str) or not history["historyId"]:
        raise _fail("INVALID_REQUEST", "Checkpoint history sidecar has an unsupported or missing history identity.")
    if history.get("modelId") != model_id:
        raise _fail("MODEL_INVALID", "Checkpoint history model identity does not match the supplied checkpoints.")
    if history.get("sourceCheckpoint") != source_checkpoint:
        raise _fail("MODEL_INVALID", "Supplied original checkpoint bytes do not match the history source checkpoint.")
    if history.get("currentCheckpoint") != current_checkpoint:
        raise _fail("MODEL_INVALID", "Supplied optimized checkpoint bytes do not match the history current checkpoint.")
    modifications = history.get("modifications")
    if not isinstance(modifications, list) or not modifications or len(modifications) > 8:
        raise _fail("INVALID_REQUEST", "Checkpoint history must contain between one and eight recorded modifications.")
    parent_sha256 = source_checkpoint.get("sha256")
    if not isinstance(parent_sha256, str) or not _SHA256_PATTERN.fullmatch(parent_sha256):
        raise _fail("INVALID_REQUEST", "Checkpoint history source fingerprint is malformed.")
    for sequence, record in enumerate(modifications, start=1):
        if not isinstance(record, dict) or type(record.get("sequence")) is not int or record.get("sequence") != sequence:
            raise _fail("INVALID_REQUEST", "Checkpoint history modification sequence is invalid.", sequence=sequence)
        if record.get("parentCheckpointSha256") != parent_sha256:
            raise _fail("INVALID_REQUEST", "Checkpoint history modification chain has a broken parent fingerprint.", sequence=sequence)
        result_sha256 = record.get("resultCheckpointSha256")
        if not isinstance(result_sha256, str) or not _SHA256_PATTERN.fullmatch(result_sha256):
            raise _fail("INVALID_REQUEST", "Checkpoint history modification fingerprint is malformed.", sequence=sequence)
        method = record.get("method")
        decision = record.get("decision")
        if not isinstance(method, dict) or method.get("kind") != "gpt2-exact-weight-transform" or not isinstance(method.get("configuration"), dict):
            raise _fail("INVALID_REQUEST", "Checkpoint history contains an unsupported modification record.", sequence=sequence)
        if not isinstance(decision, dict) or decision.get("status") != "accepted":
            raise _fail("INVALID_REQUEST", "Checkpoint history contains a modification that was not accepted.", sequence=sequence)
        parent_sha256 = result_sha256
    if parent_sha256 != current_checkpoint.get("sha256"):
        raise _fail("INVALID_REQUEST", "Checkpoint history chain does not end at the supplied optimized checkpoint.")
    return history["historyId"]


def restore_original_checkpoint(
    original_model_path: str,
    optimized_model_path: str,
    destination: str,
) -> dict[str, Any]:
    """Copy the byte-verified original GPT-2 checkpoint to a new directory.

    The optimized checkpoint's adjacent history sidecar binds this operation to
    both the original and optimized checkpoint contents. The restore copies
    only the model weights and inference files described by the checkpoint
    content identity, and it never overwrites an existing destination.
    """
    if not all(isinstance(value, str) and value for value in (original_model_path, optimized_model_path, destination)):
        raise _fail("INVALID_REQUEST", "Original checkpoint, optimized checkpoint, and new destination paths are required.")
    raw_original = Path(original_model_path).expanduser()
    raw_optimized = Path(optimized_model_path).expanduser()
    raw_destination = Path(destination).expanduser()
    if raw_destination.exists() or raw_destination.is_symlink():
        raise _fail("INVALID_REQUEST", "Restore destination already exists; choose a new path.")
    if raw_original.is_symlink() or raw_optimized.is_symlink():
        raise _fail("INVALID_REQUEST", "Checkpoint directory paths must not be symbolic links.")
    original_path = raw_original.resolve()
    optimized_path = raw_optimized.resolve()
    destination_path = raw_destination.resolve()
    if not original_path.is_dir() or not optimized_path.is_dir():
        raise _fail("INVALID_REQUEST", "Restore requires local original and optimized checkpoint directories.")
    destination_name = destination_path.name
    if not _SAFE_DESTINATION_NAME_PATTERN.fullmatch(destination_name) or destination_name in {".", ".."}:
        raise _fail("INVALID_REQUEST", "Restore destination basename must use 1 to 128 safe ASCII letters, digits, dots, underscores, or hyphens.")
    if any(destination_path == source or destination_path.is_relative_to(source) for source in (original_path, optimized_path)):
        raise _fail("INVALID_REQUEST", "Restore destination must be outside both supplied checkpoint directories.")

    original_manifest = inspect_model(str(original_path), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
    optimized_manifest = inspect_model(str(optimized_path), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
    if original_manifest.get("architecture") != "gpt2" or optimized_manifest.get("architecture") != "gpt2":
        raise _fail("MODEL_ARCHITECTURE_UNSUPPORTED", "Original restore is currently verified for GPT-2 checkpoints only.")
    history_name = f"{optimized_path.name}{_HISTORY_SUFFIX}"
    history_path = optimized_path.parent / history_name
    history = _read_restore_history(history_path)
    history_id = _validate_restore_history(
        history,
        model_id=original_manifest["modelId"],
        source_checkpoint=original_manifest["checkpointContent"],
        current_checkpoint=optimized_manifest["checkpointContent"],
    )
    files = original_manifest["checkpointContent"].get("files")
    if not isinstance(files, list) or not files:
        raise _fail("MODEL_INVALID", "Original checkpoint does not have a valid file manifest.")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    created_files: list[tuple[Path, int, int]] = []
    created_dirs: list[Path] = []
    destination_created = False
    try:
        with tempfile.TemporaryDirectory(prefix=f".{destination_name}.alter-restore-", dir=destination_path.parent) as temporary:
            staging = Path(temporary) / "original"
            staging.mkdir()
            for row in files:
                if not isinstance(row, dict) or not isinstance(row.get("file"), str):
                    raise _fail("MODEL_INVALID", "Original checkpoint file manifest contains an invalid path.")
                relative = PurePosixPath(row["file"])
                if relative.is_absolute() or not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
                    raise _fail("MODEL_INVALID", "Original checkpoint file manifest contains an unsafe path.")
                source_file = original_path.joinpath(*relative.parts)
                if source_file.is_symlink() or not source_file.is_file():
                    raise _fail("MODEL_INVALID", "Original checkpoint content file is missing or is a symbolic link.", file=relative.as_posix())
                target_file = staging.joinpath(*relative.parts)
                target_file.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copyfile(source_file, target_file, follow_symlinks=False)
                except OSError as exc:
                    raise _fail("CHECKPOINT_RESTORE_FAILED", "Could not stage an original checkpoint file.", file=relative.as_posix(), reason=str(exc)) from exc

            staged_manifest = inspect_model(str(staging), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
            if staged_manifest.get("checkpointContent") != original_manifest["checkpointContent"]:
                raise _fail("CHECKPOINT_RESTORE_FAILED", "Staged original checkpoint bytes do not match the verified source fingerprint.")

            destination_path.mkdir()
            destination_created = True
            for row in files:
                relative = PurePosixPath(row["file"])
                staged_file = staging.joinpath(*relative.parts)
                final_file = destination_path.joinpath(*relative.parts)
                missing_parents = []
                parent = final_file.parent
                while parent != destination_path and not parent.exists():
                    missing_parents.append(parent)
                    parent = parent.parent
                for created_dir in reversed(missing_parents):
                    created_dir.mkdir()
                    created_dirs.append(created_dir)
                os.link(staged_file, final_file)
                metadata = final_file.stat()
                created_files.append((final_file, metadata.st_dev, metadata.st_ino))

            restored_manifest = inspect_model(str(destination_path), max_model_bytes=DEFAULT_BUDGET["maxModelBytes"])
            if restored_manifest.get("checkpointContent") != original_manifest["checkpointContent"]:
                raise _fail("CHECKPOINT_RESTORE_FAILED", "Restored checkpoint bytes do not match the verified original fingerprint.")
    except EngineError:
        for path, device, inode in reversed(created_files):
            try:
                metadata = path.lstat()
                if metadata.st_dev == device and metadata.st_ino == inode:
                    path.unlink()
            except OSError:
                pass
        for path in reversed(created_dirs):
            try:
                path.rmdir()
            except OSError:
                pass
        if destination_created:
            try:
                destination_path.rmdir()
            except OSError:
                pass
        raise
    except OSError as exc:
        for path, device, inode in reversed(created_files):
            try:
                metadata = path.lstat()
                if metadata.st_dev == device and metadata.st_ino == inode:
                    path.unlink()
            except OSError:
                pass
        for path in reversed(created_dirs):
            try:
                path.rmdir()
            except OSError:
                pass
        if destination_created:
            try:
                destination_path.rmdir()
            except OSError:
                pass
        raise _fail("CHECKPOINT_RESTORE_FAILED", "Could not publish the verified original checkpoint without replacing an existing destination.", reason=str(exc)) from exc

    return {
        "schemaVersion": "1.0",
        "operation": "checkpoint-restore-original",
        "modelId": original_manifest["modelId"],
        "historyId": history_id,
        "originalCheckpoint": original_manifest["checkpointContent"],
        "destination": str(destination_path),
        "contentVerified": True,
    }
