from __future__ import annotations

import argparse
import html
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from . import __version__
from .adapters import capability_report
from .checkpoint_export import export_optimized_checkpoint, restore_original_checkpoint
from .errors import EngineError
from .evaluation import evaluate_gpt2, read_evaluation_request
from .experiments import (
    DEFAULT_BUDGET,
    MAX_SAFE_INTEGER,
    create_artifact,
    run_activation_patch,
    run_autonomous_optimization,
    run_dataset_experiment,
    run_experiment,
    scan_components,
    validate_artifact,
)
from .interpretability import SUPPORTED_LOCATIONS
from .metadata_reader import inspect_model_metadata
from .safetensors import inspect_model, list_tensors, tensor_stats


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def _write_output(path: str, value: Any) -> None:
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise EngineError("INVALID_REQUEST", "Output path already exists; choose a new path to avoid overwriting files.")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (_dump(value) + "\n").encode("utf-8")
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as output:
            temporary_name = output.name
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        if target.exists():
            raise EngineError("INVALID_REQUEST", "Output path already exists; choose a new path to avoid overwriting files.")
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass


def _write_text_output(path: str, value: str) -> None:
    """Atomically write UTF-8 text to a new path without replacing a file."""
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise EngineError("INVALID_REQUEST", "Output path already exists; choose a new path to avoid overwriting files.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as output:
            temporary_name = output.name
            output.write(value.encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        # A hard link creates the destination only if it is still absent.
        os.link(temporary_name, target)
        os.unlink(temporary_name)
        temporary_name = None
    except FileExistsError as exc:
        raise EngineError("INVALID_REQUEST", "Output path already exists; choose a new path to avoid overwriting files.") from exc
    finally:
        if temporary_name:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass


def _emit(value: Any, *, as_json: bool) -> None:
    if as_json:
        print(_dump(value))
    else:
        if isinstance(value, dict):
            for key, item in value.items():
                print(f"{key}: {item}")
        else:
            print(_dump(value))


def _add_common_model_limits(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"], help="Maximum combined Safetensors size (default: 10 GiB).")


def _native_setup_command() -> str:
    launcher = "py -3" if os.name == "nt" else "python3"
    return f'{launcher} -m pip install -e "packages/engine[native]"'


def _version_release(value: str) -> tuple[tuple[int, ...], bool] | None:
    match = re.match(r"^\s*[vV]?(\d+(?:\.\d+)*)(.*)$", value)
    if not match:
        return None
    release = tuple(int(part) for part in match.group(1).split("."))
    suffix = match.group(2).split("+", 1)[0].lower()
    is_prerelease = bool(re.search(r"(?:^|[.\-])(?:a|alpha|b|beta|rc|dev)\d*", suffix))
    return release, is_prerelease


def _version_is_compatible(value: str | None, *, minimum: tuple[int, ...], maximum_exclusive: tuple[int, ...] | None = None) -> bool:
    if value is None:
        return False
    parsed = _version_release(value)
    if parsed is None:
        return False
    release, is_prerelease = parsed
    width = max(len(release), len(minimum), len(maximum_exclusive or ()))
    normalized_release = release + (0,) * (width - len(release))
    normalized_minimum = minimum + (0,) * (width - len(minimum))
    normalized_maximum = maximum_exclusive + (0,) * (width - len(maximum_exclusive)) if maximum_exclusive else None
    if normalized_release < normalized_minimum or normalized_release == normalized_minimum and is_prerelease:
        return False
    return normalized_maximum is None or normalized_release < normalized_maximum


def _model_inspect(args: argparse.Namespace) -> int:
    manifest = inspect_model(args.path, max_model_bytes=args.max_model_bytes)
    if args.json:
        _emit(manifest, as_json=True)
    else:
        print(f"Model: {manifest['displayName']}")
        print(f"Architecture: {manifest['architecture']}")
        print(f"Parameters: {manifest['parameterCount']:,}")
        print(f"Layers: {manifest.get('architectureDetails', {}).get('layers', 'unknown')}")
        print(f"Tensors: {manifest['tensorCount']:,}")
        print(f"File size: {manifest['totalFileBytes']:,} bytes")
        print("Supported operations: " + ", ".join(manifest["supportedOperations"]))
        for limitation in manifest["limitations"]:
            print(f"Limitation: {limitation}")
    return 0


def _model_evaluate(args: argparse.Namespace) -> int:
    request, request_bytes = read_evaluation_request(args.input)
    result = evaluate_gpt2(
        args.path,
        request,
        request_bytes=request_bytes,
        max_model_bytes=args.max_model_bytes,
        max_cpu_bytes=args.max_memory,
        max_context_tokens=args.max_context,
        max_examples=args.max_examples,
        max_target_tokens=args.max_target_tokens,
        max_forward_passes=args.max_forward_passes,
        max_operation_ms=args.timeout * 1000,
    )
    if args.output:
        _write_output(args.output, result)
    if args.json:
        _emit(result, as_json=True)
    else:
        print(f"Evaluation: {result['evaluationId']}")
        print(f"Model: {result['modelId']}")
        print(f"Mode: {result['mode']}")
        for key, value in result["metrics"].items():
            if key != "bins":
                print(f"{key}: {value}")
        print(f"Forward passes: {result['resourceUsage']['forwardPasses']}")
        print(f"Elapsed: {result['resourceUsage']['elapsedMs']:.1f} ms (CPU)")
        if args.output:
            print(f"Saved: {args.output}")
    return 0


def _metadata_inspect(args: argparse.Namespace) -> int:
    """Tier 0 inspection: read local model config and Safetensors headers only."""
    report = inspect_model_metadata(args.path, max_model_bytes=args.max_model_bytes)
    if args.json:
        _emit(report, as_json=True)
        return 0
    spec = report["spec"]
    layout = report["attentionLayout"]
    parameter_count = report["parameterCount"]
    tensor_bytes = report["tensorBytes"]
    formatted_parameters = f"{parameter_count:,}" if type(parameter_count) is int and parameter_count >= 0 else "unknown"
    formatted_tensor_bytes = f"{tensor_bytes:,}" if type(tensor_bytes) is int and tensor_bytes >= 0 else "unknown"
    print(f"Model type: {spec.get('modelType') or 'unknown'}")
    print(f"Family: {spec['familyId']}")
    print(f"Execution support: {report['supportStatus']}")
    print(f"Parameters: {formatted_parameters} ({report['parameterCountConfidence']})")
    print(f"Layers: {report.get('layerCount') or 'unknown'}")
    print(f"Attention: query heads={layout.get('queryHeads') or 'unknown'}, KV heads={layout.get('kvHeads') or 'unknown'}, head dim={layout.get('headDim') or 'unknown'}")
    print(f"Tensors: {report['tensorCount']:,}")
    print(f"Tensor storage described by headers: {formatted_tensor_bytes} bytes")
    print("Read scope: config.json, optional Safetensors index, and Safetensors headers only; tensor payloads were not loaded.")
    for warning in report["warnings"]:
        print(f"Note: {warning}")
    return 0


def _model_tensors(args: argparse.Namespace) -> int:
    tensors = list_tensors(
        args.path,
        name=args.name,
        layer=args.layer,
        component=args.component,
        dtype=args.dtype,
        limit=args.limit,
        max_model_bytes=args.max_model_bytes,
    )
    if args.json:
        _emit({"tensors": tensors, "returned": len(tensors), "limit": args.limit}, as_json=True)
    else:
        for tensor in tensors:
            print(f"{tensor['name']}  {tensor['dtype']}  {tensor['shape']}  {tensor['elementCount']:,} elements")
        print(f"Listed {len(tensors)} tensor(s); cap {args.limit}.")
    return 0


def _model_stats(args: argparse.Namespace) -> int:
    stats = tensor_stats(
        args.path,
        args.tensor,
        max_elements=args.max_elements,
        seed=args.seed,
        max_model_bytes=args.max_model_bytes,
    )
    if args.json:
        _emit(stats, as_json=True)
    else:
        print(f"Tensor: {stats['tensor']} {stats['dtype']} {stats['shape']}")
        print(f"Elements sampled: {stats['sampledElementCount']:,} / {stats['elementCount']:,}")
        for key in ("minimum", "maximum", "mean", "variance", "standardDeviation", "l1Norm", "l2Norm", "maxAbsoluteValue", "zeroCount", "zeroFraction", "nonFiniteCount"):
            print(f"{key}: {stats[key]}")
        if stats["sampling"]["approximate"]:
            print("Sampling: deterministic stride (approximate)")
    return 0


def _doctor(*, as_json: bool) -> int:
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    cuda_available = None
    cuda_version = None
    try:
        transformers_version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        transformers_version = None
    try:
        safetensors_version = importlib.metadata.version("safetensors")
    except importlib.metadata.PackageNotFoundError:
        safetensors_version = None
    requirements = {
        "torch": ">=2.4",
        "transformers": ">=4.45,<5",
        "safetensors": ">=0.4",
    }
    dependency_versions = {
        "torch": torch_version,
        "transformers": transformers_version,
        "safetensors": safetensors_version,
    }
    dependency_checks = {
        "torch": {
            "installedVersion": torch_version,
            "required": requirements["torch"],
            "compatible": _version_is_compatible(torch_version, minimum=(2, 4)),
        },
        "transformers": {
            "installedVersion": transformers_version,
            "required": requirements["transformers"],
            "compatible": _version_is_compatible(transformers_version, minimum=(4, 45), maximum_exclusive=(5,)),
        },
        "safetensors": {
            "installedVersion": safetensors_version,
            "required": requirements["safetensors"],
            "compatible": _version_is_compatible(safetensors_version, minimum=(0, 4)),
        },
    }
    available = all(item["compatible"] for item in dependency_checks.values())
    operations = ["safetensors-inspection", "tensor-statistics"]
    if available:
        operations.extend([
            "next-token-evaluation",
            "mlp-channel-ablation",
            "attention-head-ablation",
            "layer-contribution-ablation",
            "activation-scaling",
            "weight-masking",
            "component-importance-scan",
            "autonomous-optimization",
            "checkpoint-export",
            "activation-capture",
            "activation-patching",
        ])
    info = {
        "alterVersion": __version__,
        "pythonVersion": platform.python_version(),
        "nodeVersion": os.environ.get("ALTER_NODE_VERSION"),
        "pythonExecutable": sys.executable,
        "operatingSystem": platform.platform(),
        "nativeBackendAvailable": available,
        "dependencies": dependency_versions,
        "dependencyChecks": dependency_checks,
        "cudaAvailable": cuda_available,
        "cudaRuntimeVersion": cuda_version,
        "nativeComputeDevice": "cpu",
        "deviceWideFreeGpuBytes": {"value": None, "source": "unknown"},
        "modelFormats": ["safetensors", "Hugging Face model directory with Safetensors weights"],
        "architectures": [
            "GPT-2 compatible causal language models",
            "Llama causal language models (limited CPU-only, tiny-fixture verified)",
        ],
        "adapterCapabilities": capability_report(),
        "operations": operations,
        "nativeSetup": f"{_native_setup_command()} (from the repository root)",
    }
    if as_json:
        _emit(info, as_json=True)
    else:
        print(f"Alter: {info['alterVersion']}")
        print(f"Python: {info['pythonVersion']} ({info['pythonExecutable']})")
        print(f"Operating system: {info['operatingSystem']}")
        print(f"Native backend: {'available' if available else 'not installed'}")
        print(f"PyTorch: {torch_version or 'not installed'}")
        print(f"Transformers: {transformers_version or 'not installed'}")
        print(f"Safetensors: {safetensors_version or 'not installed'}")
        for name, check in dependency_checks.items():
            if not check["compatible"]:
                print(f"Incompatible {name}: found {check['installedVersion'] or 'not installed'}; requires {check['required']}")
        print("Native compute: CPU only")
        print("Device-wide free GPU memory: unknown (not queried)")
        print("Adapters:")
        for adapter in info["adapterCapabilities"]:
            status = "native execution" if adapter["baselineInference"] else "inspection only"
            print(f"  {adapter['architecture']}: {status}; interventions={len(adapter['interventions'])}")
        if not available:
            print(f"Setup from the repository root: {_native_setup_command()}")
    return 0 if available else 1


_MAX_EVALUATION_BYTES = 4 * 1024 * 1024


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON object key {key!r}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON numeric constant {value}")


def _read_evaluation(path: str) -> dict[str, Any]:
    try:
        with Path(path).expanduser().open("rb") as handle:
            payload = handle.read(_MAX_EVALUATION_BYTES + 1)
    except OSError as exc:
        raise EngineError("INVALID_REQUEST", "Could not read evaluation JSON.", {"reason": str(exc)}) from exc
    if len(payload) > _MAX_EVALUATION_BYTES:
        raise EngineError(
            "MEMORY_BUDGET_EXCEEDED",
            "Evaluation JSON exceeds the 4 MiB input limit.",
            {"maxBytes": _MAX_EVALUATION_BYTES},
        )
    try:
        text = payload.decode("utf-8")
        data = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise EngineError("INVALID_REQUEST", "Could not read evaluation JSON.", {"reason": str(exc)}) from exc
    if not isinstance(data, dict) or not isinstance(data.get("examples"), list):
        raise EngineError("INVALID_REQUEST", "Evaluation JSON must be an object containing an examples array.")
    data.setdefault("metric", "target-token-probability")
    return data


def _read_bounded_json_object(path: str, *, label: str) -> tuple[dict[str, Any], bytes]:
    """Read one bounded JSON object, preserving the exact input bytes for hashing."""
    subject = f"optimizer {label}"
    try:
        with Path(path).expanduser().open("rb") as handle:
            payload = handle.read(_MAX_EVALUATION_BYTES + 1)
    except OSError as exc:
        raise EngineError("INVALID_REQUEST", f"Could not read {subject} JSON.", {"reason": str(exc)}) from exc
    if len(payload) > _MAX_EVALUATION_BYTES:
        raise EngineError(
            "MEMORY_BUDGET_EXCEEDED",
            f"Optimizer {label} JSON exceeds the 4 MiB input limit.",
            {"maxBytes": _MAX_EVALUATION_BYTES},
        )
    try:
        data = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise EngineError("INVALID_REQUEST", f"Could not read {subject} JSON.", {"reason": str(exc)}) from exc
    if not isinstance(data, dict):
        raise EngineError("INVALID_REQUEST", f"Optimizer {label} JSON must contain an object.")
    return data, payload


def _read_json_request(path: str) -> dict[str, Any]:
    """Read one bounded request object while rejecting duplicate JSON keys."""
    return _read_bounded_json_object(path, label="request")[0]


def _read_optimizer_result(path: str) -> dict[str, Any]:
    """Read one bounded OptimizationResult v1 JSON object."""
    return _read_bounded_json_object(path, label="result")[0]


def _spec_from_args(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    model_path = str(Path(args.path).expanduser().resolve())
    manifest = inspect_model(model_path, max_model_bytes=args.max_model_bytes)
    if args.evaluation:
        evaluation = _read_evaluation(args.evaluation)
        if args.metric is not None:
            evaluation["metric"] = args.metric
    else:
        if args.prompt is None or args.target_token is None:
            raise EngineError("INVALID_REQUEST", "Provide --evaluation or both --prompt and --target-token.")
        evaluation = {"metric": args.metric or "target-token-probability", "examples": [{"inputText": args.prompt, "targetText": args.target_token}]}
    if args.negative_token is not None:
        if evaluation.get("metric") != "logit-difference":
            raise EngineError("INVALID_REQUEST", "--negative-token is only valid with --metric logit-difference.")
        if "negativeTokenId" in evaluation or "negativeTokenText" in evaluation:
            raise EngineError("INVALID_REQUEST", "Do not combine --negative-token with an evaluation-file negative token.")
        evaluation["negativeTokenText"] = args.negative_token
    if args.intervention == "weight-masking":
        if args.tensor is None or args.flat_index is None:
            raise EngineError("INVALID_REQUEST", "weight-masking requires --tensor and --flat-index.")
        if args.layer is not None or args.channel is not None or args.head is not None or args.component is not None or args.scale is not None:
            raise EngineError("INVALID_REQUEST", "Layer, channel, head, component, and scale flags are not valid for weight-masking.")
        if args.token_positions:
            raise EngineError("INVALID_REQUEST", "--token-positions is not valid for weight-masking.")
        intervention = {"kind": args.intervention, "tensorName": args.tensor, "flatIndex": args.flat_index}
        if args.mask_value is not None:
            intervention["maskValue"] = args.mask_value
    else:
        if args.tensor is not None or args.flat_index is not None or args.mask_value is not None:
            raise EngineError("INVALID_REQUEST", "--tensor, --flat-index, and --mask-value are only valid for weight-masking.")
        if args.layer is None:
            raise EngineError("INVALID_REQUEST", "This intervention requires --layer.")
        intervention = {"kind": args.intervention, "layer": args.layer}
    if args.intervention == "mlp-channel-ablation":
        intervention["neuron"] = args.channel
    elif args.intervention == "attention-head-ablation":
        intervention["head"] = args.head
    elif args.intervention in ("layer-contribution-ablation", "activation-scaling"):
        intervention["component"] = args.component
        if args.intervention == "activation-scaling":
            intervention["scale"] = args.scale
    if args.token_positions:
        intervention["tokenPositions"] = args.token_positions
    budget = DEFAULT_BUDGET | {
        "maxModelBytes": args.max_model_bytes,
        "maxCpuBytes": args.max_memory,
        "maxContextTokens": args.max_context,
        "maxEvaluationExamples": args.max_examples,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    spec = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cpu",
        "evaluation": evaluation,
        "interventions": [intervention],
        "resourceBudget": budget,
    }
    return spec, model_path


def _experiment_run(args: argparse.Namespace) -> int:
    spec, model_path = _spec_from_args(args)

    def progress(done: int, total: int) -> None:
        if not args.json:
            print(f"Experiment progress: {done}/{total} forward passes", file=sys.stderr, flush=True)

    result = run_experiment(spec, model_path=model_path, device_name=args.device, progress=progress)
    artifact = create_artifact(spec, result, model_path=model_path)
    if args.output:
        _write_output(args.output, artifact)
    if args.json:
        _emit({"result": result, "artifactPath": str(Path(args.output).expanduser().resolve()) if args.output else None}, as_json=True)
    else:
        metric_label = {
            "target-token-probability": "target-token probability",
            "logit-difference": "positive-minus-negative logit difference",
            "cross-entropy": "next-token cross-entropy",
            "perplexity": "token-level perplexity",
        }[result["baseline"]["metric"]]
        print(f"Experiment: {result['experimentId']}")
        print(f"Baseline {metric_label}: {result['baseline']['value']:.8f}")
        print(f"Modified {metric_label}: {result['modified']['value']:.8f}")
        print(f"Change: {result['metrics']['deltaMean']:+.8f}")
        print(f"Elapsed: {result['elapsedMs']:.1f} ms")
        if args.output:
            print(f"Artifact: {Path(args.output).expanduser().resolve()}")
        for limitation in result["limitations"]:
            print(f"Limitation: {limitation}")
    return 0


def _experiment_patch(args: argparse.Namespace) -> int:
    model_path = str(Path(args.path).expanduser().resolve())
    manifest = inspect_model(model_path, max_model_bytes=args.max_model_bytes)
    evaluation: dict[str, Any] = {"metric": args.metric, "targetText": args.target_token}
    if args.negative_token is not None:
        if args.metric != "logit-difference":
            raise EngineError("INVALID_REQUEST", "--negative-token is only valid with --metric logit-difference.")
        evaluation["negativeTokenText"] = args.negative_token
    if args.metric == "logit-difference" and args.negative_token is None:
        raise EngineError("INVALID_REQUEST", "--negative-token is required with --metric logit-difference.")
    budget = DEFAULT_BUDGET | {
        "maxModelBytes": args.max_model_bytes,
        "maxCpuBytes": args.max_memory,
        "maxContextTokens": args.max_context,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    spec = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cpu",
        "reference": {"inputText": args.reference_prompt},
        "comparison": {"inputText": args.comparison_prompt},
        "evaluation": evaluation,
        "patch": {
            "layer": args.layer,
            "location": args.location,
            "sourcePositions": args.source_positions,
            "destinationPositions": args.destination_positions,
        },
        "resourceBudget": budget,
    }
    result = run_activation_patch(spec, model_path=model_path, device_name=args.device)
    if args.output:
        _write_output(args.output, result)
    if args.json:
        _emit({"result": result, "outputPath": str(Path(args.output).expanduser().resolve()) if args.output else None}, as_json=True)
    else:
        print(f"Activation patch: {result['experimentId']}")
        print(f"Reference {args.metric}: {result['metrics']['referenceValue']:.8f}")
        print(f"Comparison {args.metric}: {result['metrics']['comparisonValue']:.8f}")
        print(f"Patched {args.metric}: {result['metrics']['patchedValue']:.8f}")
        if "normalizedRecovery" in result["metrics"]:
            print(f"Normalized recovery: {result['metrics']['normalizedRecovery']:+.8f}")
        print(f"Elapsed: {result['elapsedMs']:.1f} ms")
        if args.output:
            print(f"Result: {Path(args.output).expanduser().resolve()}")
        for limitation in result["limitations"]:
            print(f"Limitation: {limitation}")
    return 0


_MAX_DATASET_BYTES = 16 * 1024 * 1024
_MAX_DATASET_LINE_BYTES = 1024 * 1024


def _read_jsonl_dataset(path: str, *, max_examples: int = DEFAULT_BUDGET["maxEvaluationExamples"]) -> list[dict[str, Any]]:
    if type(max_examples) is not int or max_examples <= 0:
        raise EngineError("INVALID_REQUEST", "max-examples must be a positive integer.")
    rows: list[dict[str, Any]] = []
    total_bytes = 0
    try:
        with Path(path).expanduser().open("rb") as handle:
            line_number = 0
            while True:
                raw_line = handle.readline(_MAX_DATASET_LINE_BYTES + 1)
                if not raw_line:
                    break
                line_number += 1
                total_bytes += len(raw_line)
                if total_bytes > _MAX_DATASET_BYTES:
                    raise EngineError(
                        "MEMORY_BUDGET_EXCEEDED",
                        "Dataset JSONL exceeds the 16 MiB input limit.",
                        {"maxBytes": _MAX_DATASET_BYTES},
                    )
                if len(raw_line) > _MAX_DATASET_LINE_BYTES:
                    raise EngineError(
                        "MEMORY_BUDGET_EXCEEDED",
                        "Dataset JSONL line exceeds the 1 MiB input limit.",
                        {"line": line_number, "maxLineBytes": _MAX_DATASET_LINE_BYTES},
                    )
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise EngineError("INVALID_REQUEST", "Dataset JSONL must be valid UTF-8.", {"line": line_number}) from exc
                if not line.strip():
                    continue
                if len(rows) >= max_examples:
                    raise EngineError(
                        "MEMORY_BUDGET_EXCEEDED",
                        "Dataset exceeds max-examples.",
                        {"maxExamples": max_examples},
                    )
                try:
                    value = json.loads(
                        line,
                        object_pairs_hook=_reject_duplicate_json_keys,
                        parse_constant=_reject_json_constant,
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    raise EngineError("INVALID_REQUEST", "Dataset JSONL contains invalid JSON.", {"line": line_number, "reason": str(exc)}) from exc
                if not isinstance(value, dict):
                    raise EngineError("INVALID_REQUEST", "Each dataset JSONL row must be an object.", {"line": line_number})
                rows.append(value)
    except OSError as exc:
        raise EngineError("INVALID_REQUEST", "Could not read dataset JSONL.", {"reason": str(exc)}) from exc
    return rows


def _experiment_dataset(args: argparse.Namespace) -> int:
    seed = getattr(args, "seed", 0)
    if type(seed) is not int or not -MAX_SAFE_INTEGER <= seed <= MAX_SAFE_INTEGER:
        raise EngineError("INVALID_REQUEST", "seed must be a safe integer between -9007199254740991 and 9007199254740991.")
    model_path = str(Path(args.path).expanduser().resolve())
    manifest = inspect_model(model_path, max_model_bytes=args.max_model_bytes)
    dataset = _read_jsonl_dataset(args.dataset, max_examples=args.max_examples)
    if not dataset:
        raise EngineError("INVALID_REQUEST", "Dataset JSONL is empty.")
    if args.negative_token is not None and args.metric != "logit-difference":
        raise EngineError("INVALID_REQUEST", "--negative-token is only valid with --metric logit-difference.")
    intervention: dict[str, Any] = {"kind": args.intervention}
    if args.intervention == "weight-masking":
        if args.tensor is None or args.flat_index is None:
            raise EngineError("INVALID_REQUEST", "weight-masking requires --tensor and --flat-index.")
        intervention.update({"tensorName": args.tensor, "flatIndex": args.flat_index})
        if args.mask_value is not None:
            intervention["maskValue"] = args.mask_value
    else:
        if args.layer is None:
            raise EngineError("INVALID_REQUEST", "This intervention requires --layer.")
        intervention["layer"] = args.layer
        if args.intervention == "mlp-channel-ablation":
            if args.channel is None:
                raise EngineError("INVALID_REQUEST", "mlp-channel-ablation requires --channel.")
            intervention["neuron"] = args.channel
        elif args.intervention == "attention-head-ablation":
            if args.head is None:
                raise EngineError("INVALID_REQUEST", "attention-head-ablation requires --head.")
            intervention["head"] = args.head
        elif args.intervention in ("layer-contribution-ablation", "activation-scaling"):
            if args.component is None:
                raise EngineError("INVALID_REQUEST", f"{args.intervention} requires --component.")
            intervention["component"] = args.component
            if args.intervention == "activation-scaling":
                if args.scale is None:
                    raise EngineError("INVALID_REQUEST", "activation-scaling requires --scale.")
                intervention["scale"] = args.scale
    if args.token_positions:
        intervention["tokenPositions"] = args.token_positions
    evaluation: dict[str, Any] = {"metric": args.metric, "seed": seed, "bootstrapSamples": args.bootstrap_samples}
    if args.negative_token:
        evaluation["negativeTokenText"] = args.negative_token
    budget = DEFAULT_BUDGET | {
        "maxModelBytes": args.max_model_bytes,
        "maxCpuBytes": args.max_memory,
        "maxContextTokens": args.max_context,
        "maxEvaluationExamples": args.max_examples,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    request = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cpu",
        "dataset": dataset,
        "evaluation": evaluation,
        "intervention": intervention,
        "resourceBudget": budget,
    }
    result = run_dataset_experiment(request, model_path=model_path, device_name=args.device)
    if args.output:
        _write_output(args.output, result)
    if args.json:
        _emit({"result": result, "outputPath": str(Path(args.output).expanduser().resolve()) if args.output else None}, as_json=True)
    else:
        print(f"Dataset experiment: {result['experimentId']}")
        print(f"Status: {result['status']} ({result['completedCount']}/{result['exampleCount']} completed)")
        print(f"Mean delta: {result['aggregate']['deltaMean']}")
        print(f"Median delta: {result['aggregate']['deltaMedian']}")
        if args.output:
            print(f"Result: {Path(args.output).expanduser().resolve()}")
    return 0 if result["status"] != "failed" else 1


def _scan_candidates(manifest: dict[str, Any], component_type: str, layer_filter: int | None, limit: int) -> list[dict[str, Any]]:
    if limit < 1:
        raise EngineError("INVALID_REQUEST", "max-components must be greater than zero.")
    architecture = manifest.get("architectureDetails", {})
    if manifest.get("architecture") != "gpt2":
        raise EngineError("MODEL_ARCHITECTURE_UNSUPPORTED", "Native importance scans currently support GPT-2 compatible models only.")
    layers = sorted({tensor.get("layer") for tensor in manifest["tensors"] if isinstance(tensor.get("layer"), int)})
    if layer_filter is not None:
        if layer_filter < 0 or layer_filter not in layers:
            raise EngineError("INVALID_REQUEST", "Requested scan layer is not present in the model.", {"layer": layer_filter})
        layers = [layer_filter]
    candidates: list[dict[str, Any]] = []
    if component_type == "mlp-channel":
        mlp_widths = {
            tensor["layer"]: tensor["shape"][-1]
            for tensor in manifest["tensors"]
            if tensor.get("component") == "mlp" and tensor.get("name", "").endswith(".mlp.c_fc.weight") and len(tensor.get("shape", [])) >= 2
        }
        for layer in layers:
            for neuron in range(mlp_widths.get(layer, 0)):
                candidates.append({"kind": "mlp-channel-ablation", "layer": layer, "neuron": neuron})
                if len(candidates) >= limit:
                    return candidates
    elif component_type == "attention-head":
        head_count = architecture.get("attentionHeads")
        if not isinstance(head_count, int) or head_count < 1:
            raise EngineError("MODEL_INVALID", "GPT-2 config does not include a valid attention head count.")
        for layer in layers:
            for head in range(head_count):
                candidates.append({"kind": "attention-head-ablation", "layer": layer, "head": head})
                if len(candidates) >= limit:
                    return candidates
    else:
        for layer in layers:
            for component in ("attn", "mlp"):
                candidates.append({"kind": "layer-contribution-ablation", "layer": layer, "component": component})
                if len(candidates) >= limit:
                    return candidates
    if not candidates:
        raise EngineError("INVALID_REQUEST", "No components matched the requested scan type and layer.")
    return candidates


def _experiment_scan(args: argparse.Namespace) -> int:
    model_path = str(Path(args.path).expanduser().resolve())
    manifest = inspect_model(model_path, max_model_bytes=args.max_model_bytes)
    evaluation = _read_evaluation(args.evaluation)
    candidates = _scan_candidates(manifest, args.component, args.layer, args.max_components)
    budget = DEFAULT_BUDGET | {
        "maxModelBytes": args.max_model_bytes,
        "maxCpuBytes": args.max_memory,
        "maxContextTokens": args.max_context,
        "maxCandidateComponents": args.max_components,
        "maxEvaluationExamples": args.max_examples,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    request = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cpu",
        "evaluation": evaluation,
        "candidates": candidates,
        "resourceBudget": budget,
    }

    def progress(done: int, total: int) -> None:
        if not args.json:
            print(f"Scan progress: {done}/{total} forward passes", file=sys.stderr, flush=True)

    result = scan_components(request, model_path=model_path, device_name=args.device, progress=progress)
    if args.output:
        _write_output(args.output, result)
    if args.json:
        _emit({"result": result, "outputPath": str(Path(args.output).expanduser().resolve()) if args.output else None}, as_json=True)
    else:
        print(f"Model: {result['modelId']}")
        print(f"Baseline mean target-token probability: {result['baselineMetric']:.8f}")
        print(f"Candidates evaluated: {result['candidateCount']}")
        for rank, candidate in enumerate(result["rankedCandidates"], start=1):
            print(f"{rank}. {candidate['candidateId']}  Δ={candidate['absoluteChange']:+.8f}")
        if args.output:
            print(f"Scan output: {Path(args.output).expanduser().resolve()}")
        for limitation in result["limitations"]:
            print(f"Limitation: {limitation}")
    return 0


def _experiment_optimize(args: argparse.Namespace) -> int:
    model_path = str(Path(args.path).expanduser().resolve())
    request, request_bytes = _read_bounded_json_object(args.request, label="request")
    if args.export_checkpoint:
        destination = Path(args.export_checkpoint).expanduser()
        if destination.exists() or destination.is_symlink():
            raise EngineError("INVALID_REQUEST", "Checkpoint destination already exists; choose a new path.")

    def progress(event: dict[str, Any]) -> None:
        payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        print(f"alter optimize progress: {payload}", file=sys.stderr, flush=True)

    result = run_autonomous_optimization(request, model_path=model_path, device_name=args.device, progress=progress)
    if args.output:
        _write_output(args.output, result)
    if args.export_checkpoint:
        result_bytes = (_dump(result) + "\n").encode("utf-8")
        export_optimized_checkpoint(
            model_path,
            result,
            args.export_checkpoint,
            device_name=args.device,
            optimization_request=request,
            request_bytes=request_bytes,
            result_bytes=result_bytes,
            export_id=args.export_id,
        )
        print(f"alter optimize checkpoint exported: {args.export_checkpoint}", file=sys.stderr, flush=True)
    if args.json:
        _emit({"result": result}, as_json=True)
    else:
        print(f"Optimization: {result['optimizationId']}")
        print(f"Status: {result['status']}")
        print(f"Proposed interventions: {len(result['proposedInterventions'])}")
        print(f"Accepted interventions: {len(result['acceptedInterventions'])}")
        if result["heldOut"] is not None:
            held_out = result["heldOut"]
            print(f"Held-out improvement: {held_out['orientedImprovement']:+.8f}")
            print(f"Statistical support: {result['statisticalSupport']['status']}")
        if args.output:
            print(f"Result: {Path(args.output).expanduser().resolve()}")
        if args.export_checkpoint:
            print(f"Checkpoint: {Path(args.export_checkpoint).expanduser().resolve()}")
        for limitation in result["limitations"]:
            print(f"Limitation: {limitation}")
    return 0


def _experiment_export_checkpoint(args: argparse.Namespace) -> int:
    model_path = str(Path(args.path).expanduser().resolve())
    request, request_bytes = _read_bounded_json_object(args.request, label="request")
    result, result_bytes = _read_bounded_json_object(args.result, label="result")
    exported = export_optimized_checkpoint(
        model_path,
        result,
        args.destination,
        device_name="cpu",
        optimization_request=request,
        request_bytes=request_bytes,
        result_bytes=result_bytes,
        export_id=args.export_id,
    )
    if args.json:
        _emit(exported, as_json=True)
    else:
        print(f"Checkpoint exported: {args.destination}")
        history_path = Path(args.destination).expanduser().with_name(
            f"{Path(args.destination).expanduser().name}.alter-history.v1.json"
        ).resolve()
        print(f"History: {history_path}")
        print(f"Model: {exported['modelId']}")
        print(f"Interventions: {len(exported['history']['modifications'])}")
        print(f"Execution verified: {exported['executionVerified']}")
        print(f"Maximum absolute logit difference: {exported['maxAbsLogitDifference']:.8g}")
    return 0


def _experiment_restore_original(args: argparse.Namespace) -> int:
    restored = restore_original_checkpoint(args.original, args.exported, args.destination)
    if args.json:
        _emit(restored, as_json=True)
    else:
        print(f"Original checkpoint restored: {restored['destination']}")
        print(f"Model: {restored['modelId']}")
        print(f"History: {restored['historyId']}")
        print(f"Content verified: {restored['contentVerified']}")
    return 0


def _experiment_verify(args: argparse.Namespace) -> int:
    try:
        artifact = json.loads(Path(args.artifact).expanduser().read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EngineError("INVALID_REQUEST", "Could not read experiment artifact JSON.", {"reason": str(exc)}) from exc
    validate_artifact(artifact)
    if args.json:
        _emit({"valid": True, "artifactId": artifact["artifactId"], "experimentId": artifact["result"]["experimentId"]}, as_json=True)
    else:
        print(f"Artifact is valid: {artifact['artifactId']}")
        print(f"Experiment: {artifact['result']['experimentId']}")
    return 0


def _experiment_compare(args: argparse.Namespace) -> int:
    results = []
    for filename in (args.baseline, args.modified):
        try:
            artifact = json.loads(Path(filename).expanduser().read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EngineError("INVALID_REQUEST", "Could not read comparison artifact.", {"file": filename, "reason": str(exc)}) from exc
        validate_artifact(artifact)
        results.append(artifact)
    first, second = results
    if first["model"].get("modelId") != second["model"].get("modelId"):
        raise EngineError("INVALID_REQUEST", "Artifacts refer to different model identifiers.")
    baseline_value = first["result"]["modified"]["value"]
    modified_value = second["result"]["modified"]["value"]
    value = {"modelId": first["model"]["modelId"], "firstArtifactValue": baseline_value, "secondArtifactValue": modified_value, "delta": modified_value - baseline_value}
    _emit(value, as_json=args.json)
    return 0


_WEIGHT_COMPONENTS = {
    "embed",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_o",
    "attn_qkv",
    "mlp_gate",
    "mlp_up",
    "mlp_down",
    "mlp",
    "norm",
    "lm_head",
    "other",
}
_WEIGHT_COMPONENT_ALIASES = {
    "attn": ("attn_q", "attn_k", "attn_v", "attn_o", "attn_qkv"),
    "mlp": ("mlp_gate", "mlp_up", "mlp_down", "mlp"),
}
_MAX_WEIGHT_DECODE_BYTES = 256 * 1024 * 1024


def _parse_weight_layers(values: list[str] | None) -> list[int] | None:
    if values is None:
        return None
    layers: list[int] = []
    for value in values:
        for part in value.split(","):
            token = part.strip()
            try:
                layer = int(token)
            except ValueError as exc:
                raise EngineError(
                    "INVALID_REQUEST",
                    "--layers must be comma-separated non-negative integers.",
                    {"value": value},
                ) from exc
            if layer < 0:
                raise EngineError(
                    "INVALID_REQUEST",
                    "--layers must contain only non-negative integers.",
                    {"layer": layer},
                )
            if layer not in layers:
                layers.append(layer)
    if not layers:
        raise EngineError("INVALID_REQUEST", "--layers must select at least one layer.")
    return layers


def _parse_weight_components(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    components: list[str] = []
    for value in values:
        for raw in value.split(","):
            component = raw.strip()
            if component in _WEIGHT_COMPONENT_ALIASES:
                candidates = _WEIGHT_COMPONENT_ALIASES[component]
            elif component in _WEIGHT_COMPONENTS:
                candidates = (component,)
            else:
                valid = ", ".join(
                    sorted(_WEIGHT_COMPONENTS | set(_WEIGHT_COMPONENT_ALIASES))
                )
                raise EngineError(
                    "INVALID_REQUEST",
                    "Unknown canonical component in --component.",
                    {"component": component, "valid": valid},
                )
            for candidate in candidates:
                if candidate not in components:
                    components.append(candidate)
    if not components:
        raise EngineError(
            "INVALID_REQUEST",
            "--component must select at least one canonical component.",
        )
    return components


def _validate_tensor_patterns(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    result: list[str] = []
    for value in values:
        pattern = value.strip()
        if not pattern or len(pattern) > 512:
            raise EngineError(
                "INVALID_REQUEST",
                "Tensor-name patterns must contain 1 to 512 characters.",
            )
        if pattern.startswith("regex:"):
            expression = pattern[len("regex:") :]
            if not expression:
                raise EngineError(
                    "INVALID_REQUEST", "A regex tensor-name pattern cannot be empty."
                )
            try:
                re.compile(expression)
            except re.error as exc:
                raise EngineError(
                    "INVALID_REQUEST",
                    "Invalid regular expression in --tensor-pattern.",
                    {"reason": str(exc)},
                ) from exc
        result.append(pattern)
    return result


def _collect_tensor_patterns(
    globs: list[str] | None, regexes: list[str] | None
) -> list[str] | None:
    patterns = list(globs or [])
    for expression in regexes or []:
        if not expression or len(expression) > 512:
            raise EngineError(
                "INVALID_REQUEST",
                "Tensor-name regular expressions must contain 1 to 512 characters.",
            )
        patterns.append(f"regex:{expression}")
    return _validate_tensor_patterns(patterns) if patterns else None


def _ensure_new_output_paths(*paths: str | None) -> None:
    resolved: list[Path] = []
    for raw in paths:
        if raw is None:
            continue
        path = Path(raw).expanduser().resolve()
        if path in resolved:
            raise EngineError(
                "INVALID_REQUEST", "JSON and HTML outputs must use different paths."
            )
        if path.exists():
            raise EngineError(
                "INVALID_REQUEST",
                "Output path already exists; choose a new path to avoid overwriting files.",
                {"path": str(path)},
            )
        resolved.append(path)


def _metric_map(item: dict[str, Any]) -> dict[str, Any]:
    value = item.get("metrics")
    return value if isinstance(value, dict) else {}


def _display_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return "×".join(str(part) for part in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


_HTTP_URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)


def _redact_url_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    suffix = ""
    while raw and raw[-1] in ".,;:)]}":
        suffix = raw[-1] + suffix
        raw = raw[:-1]
    try:
        parsed = urlsplit(raw)
        hostname = parsed.hostname
        if parsed.scheme not in {"http", "https"} or not hostname:
            return "[redacted URL]" + suffix
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        netloc = hostname
        if parsed.port is not None:
            netloc += f":{parsed.port}"
        # Query and fragment may carry presigned credentials; omit both.
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", "")) + suffix
    except ValueError:
        return "[redacted URL]" + suffix


def _sanitize_report_for_output(value: Any) -> Any:
    """Remove URL credentials and reject non-finite numeric JSON values."""
    if isinstance(value, dict):
        return {key: _sanitize_report_for_output(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_report_for_output(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_report_for_output(item) for item in value]
    if isinstance(value, str):
        return _HTTP_URL_PATTERN.sub(_redact_url_match, value)
    if isinstance(value, float) and not math.isfinite(value):
        raise EngineError(
            "MODEL_INVALID",
            "A report contains a non-finite JSON number and cannot be serialized.",
        )
    return value


def _report_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    raw = report.get("tensors", [])
    return (
        [item for item in raw if isinstance(item, dict)]
        if isinstance(raw, list)
        else []
    )


def _heatmap_svg(report: dict[str, Any], *, radar: bool) -> str:
    """Create an inline SVG layer × component summary from tensor metrics."""
    fields: dict[tuple[int, str], list[float]] = {}
    components: set[str] = set()
    layers: set[int] = set()
    metric_key = "signConflictRate" if radar else "relativeL2Delta"
    for tensor in _report_rows(report):
        layer = tensor.get("layerIndex")
        component = tensor.get("component")
        metrics = _metric_map(tensor)
        value = metrics.get(metric_key)
        if (
            type(layer) is not int
            or not isinstance(component, str)
            or type(value) not in (int, float)
            or not math.isfinite(float(value))
        ):
            continue
        layers.add(layer)
        components.add(component)
        fields.setdefault((layer, component), []).append(float(value))
    ordered_layers = sorted(layers)
    ordered_components = sorted(components)
    cell = 34
    left = 88
    top = 44
    width = left + max(1, len(ordered_components)) * cell + 12
    height = top + max(1, len(ordered_layers)) * cell + 16
    parts = [
        f'<svg role="img" aria-label="Layer by component heatmap using {html.escape(metric_key)}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
    ]
    parts.append(f'<text x="4" y="16" font-size="10">{html.escape(metric_key)}</text>')
    if not ordered_layers or not ordered_components:
        parts.append(
            f'<text x="8" y="{top + 18}" font-size="12">No layer-indexed tensor metrics in this report</text>'
        )
    else:
        for col, component in enumerate(ordered_components):
            x = left + col * cell + cell / 2
            parts.append(
                f'<text x="{x}" y="34" text-anchor="middle" font-size="8">{html.escape(component)}</text>'
            )
        max_abs = (
            max(
                (abs(value) for values in fields.values() for value in values),
                default=0.0,
            )
            or 1.0
        )
        for row, layer in enumerate(ordered_layers):
            y = top + row * cell
            parts.append(
                f'<text x="{left - 8}" y="{y + 21}" text-anchor="end" font-size="9">{layer}</text>'
            )
            for col, component in enumerate(ordered_components):
                values = fields.get((layer, component), [])
                if values:
                    score = max(values)
                    opacity = min(0.88, max(0.08, abs(score) / max_abs * 0.88))
                    title = f"layer {layer} · {component} · {metric_key}={score:.8g} · {len(values)} tensor(s)"
                    fill = f"rgba(188, 66, 34, {opacity:.3f})"
                else:
                    score = None
                    title = f"layer {layer} · {component} · no selected tensor"
                    fill = "#f2f0e9"
                x = left + col * cell
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="2" fill="{fill}" stroke="#d6d3ca"><title>{html.escape(title)}</title></rect>'
                )
                if score is not None:
                    parts.append(
                        f'<text x="{x + (cell - 2) / 2}" y="{y + 19}" text-anchor="middle" font-size="8">{score:.3g}</text>'
                    )
    parts.append("</svg>")
    return "".join(parts)


def _render_report_html(report: dict[str, Any], *, radar: bool) -> str:
    title = "Conflict Radar" if radar else "Weight Diff"
    source_json = json.dumps(
        report.get("sources", {}), ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    assumptions_json = json.dumps(
        report.get("noiseFloorPolicy", {}),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    limits_json = json.dumps(
        report.get("limitsApplied", {}),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    advisory_json = json.dumps(
        report.get("mergeAdvisory", {}),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    warnings = report.get("warnings", [])
    warning_text = (
        "This report describes weight geometry only. Its conflict labels do not predict merge quality."
        if radar
        else "This report compares stored weights. It does not establish behavioral change or model quality."
    )
    columns = [
        ("name", "Tensor"),
        ("status", "Status"),
        ("layerIndex", "Layer"),
        ("component", "Component"),
        ("baseShape", "Base shape"),
        ("targetShape", "Target / A shape"),
        ("modelBShape", "B shape"),
        ("baseDtype", "Base dtype"),
        ("targetDtype", "Target / A dtype"),
        ("modelBDtype", "B dtype"),
        ("addedRowsBase", "Base rows added"),
        ("addedRowsTarget", "Target rows added"),
        ("noiseFloorUsed", "Noise floor τ"),
        ("relativeL2Delta", "Relative ΔL2"),
        ("cosineSimilarity", "Cosine"),
        ("deltaCosineSimilarity", "Δ cosine"),
        ("signConflictRate", "Sign conflict"),
        ("activeOverlapFraction", "Active overlap"),
        ("magnitudeRatio", "Magnitude ratio"),
    ]
    rows: list[str] = []
    for tensor in _report_rows(report):
        metrics = _metric_map(tensor)
        fallbacks = {
            "name": tensor.get("name"),
            "status": tensor.get("status"),
            "layerIndex": tensor.get("layerIndex"),
            "component": tensor.get("component"),
            "baseShape": tensor.get("baseShape"),
            "targetShape": tensor.get("targetShape", tensor.get("modelAShape")),
            "modelBShape": tensor.get("modelBShape"),
            "baseDtype": tensor.get("baseDtype"),
            "targetDtype": tensor.get("targetDtype", tensor.get("modelADtype")),
            "modelBDtype": tensor.get("modelBDtype"),
            "addedRowsBase": tensor.get("addedRowsBase"),
            "addedRowsTarget": tensor.get(
                "addedRowsTarget", tensor.get("addedRowsModelA")
            ),
            "noiseFloorUsed": tensor.get("noiseFloorUsed"),
        }
        values = {
            key: fallbacks[key] if key in fallbacks else metrics.get(key)
            for key, _ in columns
        }
        cells = "".join(
            f"<td>{html.escape(_display_value(values[key]))}</td>" for key, _ in columns
        )
        rows.append(f"<tr>{cells}</tr>")
    headings = "".join(
        f'<th scope="col" data-key="{html.escape(key)}"><button type="button">{html.escape(label)}</button></th>'
        for key, label in columns
    )
    table_rows = (
        "".join(rows)
        or f'<tr><td colspan="{len(columns)}">No tensor entries are present.</td></tr>'
    )
    payload = json.dumps(
        report, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    payload = (
        payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    heatmap = _heatmap_svg(report, radar=radar)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Alter {title} report</title><style>
:root{{color-scheme:light;--paper:#f8f7f2;--ink:#252522;--muted:#66675f;--line:#d6d3ca;--accent:#bc4222}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 system-ui,-apple-system,sans-serif}}
main{{max-width:1200px;margin:0 auto;padding:36px 22px}}h1,h2{{font-family:Georgia,'Times New Roman',serif;font-weight:400}}h1{{font-size:clamp(30px,5vw,48px);margin:0}}h2{{font-size:26px;margin:28px 0 10px}}p{{margin:8px 0}}.sub{{color:var(--muted)}}.notice{{border-left:3px solid var(--accent);padding:10px 14px;background:#efeee8;margin:20px 0}}.meta{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px;border-block:1px solid var(--line);padding:14px 0;margin:20px 0}}.meta code{{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}}.heatmap{{overflow:auto;border-bottom:1px solid var(--line);padding-bottom:8px}}svg{{max-width:100%;height:auto}}.toolbar{{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:12px 0}}input{{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:3px;background:white;min-width:min(360px,100%)}}.table-wrap{{overflow:auto;border:1px solid var(--line)}}table{{border-collapse:collapse;width:100%;min-width:1080px;font-size:12px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}}th{{position:sticky;top:0;background:#eeede6;white-space:nowrap}}th button{{border:0;background:none;font:inherit;font-weight:700;color:inherit;cursor:pointer;padding:0}}tbody tr:hover{{background:#efeee8}}footer{{margin-top:22px;color:var(--muted);font-size:12px}}.num{{font-variant-numeric:tabular-nums}}
@media(max-width:600px){{main{{padding:24px 14px}}h2{{font-size:23px}}}}
</style></head><body><main>
<header><h1>Alter {title}</h1><p class="sub">Schema <code>{html.escape(_display_value(report.get("schemaVersion")))}</code> · created <code>{html.escape(_display_value(report.get("createdUtc")))}</code></p></header>
<p class="notice">{html.escape(warning_text)}</p>
<section class="meta"><div><strong>Sources</strong><br><code>{html.escape(source_json)}</code></div><div><strong>Noise-floor assumptions</strong><br><code>{html.escape(assumptions_json)}</code></div><div><strong>Limits applied</strong><br><code>{html.escape(limits_json)}</code></div><div><strong>Merge advisory</strong><br><code>{html.escape(advisory_json)}</code></div></section>
<section><h2>Layer × component</h2><div class="heatmap">{heatmap}</div></section>
<section><h2>Tensor measurements</h2><div class="toolbar"><label for="tensor-filter">Filter tensors</label><input id="tensor-filter" type="search" placeholder="Name, status, component…" autocomplete="off"><span id="row-count" aria-live="polite"></span></div>
<div class="table-wrap"><table><thead><tr>{headings}</tr></thead><tbody id="tensor-rows">{table_rows}</tbody></table></div></section>
<section><h2>Warnings</h2><pre>{html.escape(_display_value(warnings))}</pre></section>
<footer>Generated by Alter CLI. Reports contain weight metrics, not raw tensor values. No external scripts, fonts, or services are loaded.</footer>
</main><script type="application/json" id="alter-report-data">{payload}</script><script>
(()=>{{const table=document.querySelector('table');const body=document.getElementById('tensor-rows');const filter=document.getElementById('tensor-filter');const count=document.getElementById('row-count');let direction=1;let sortKey='name';
const rows=Array.from(body.querySelectorAll('tr'));function update(){{const term=filter.value.toLocaleLowerCase();let visible=0;for(const row of rows){{const show=row.textContent.toLocaleLowerCase().includes(term);row.hidden=!show;if(show)visible++;}}count.textContent=visible+' tensor row(s)';}}
filter.addEventListener('input',update);for(const th of table.querySelectorAll('th[data-key]')){{th.querySelector('button').addEventListener('click',()=>{{const index=Array.from(th.parentElement.children).indexOf(th);if(sortKey===th.dataset.key)direction*=-1;else{{sortKey=th.dataset.key;direction=1;}}const ordered=rows.slice().sort((a,b)=>a.children[index].textContent.localeCompare(b.children[index].textContent,undefined,{{numeric:true}})*direction);for(const row of ordered)body.appendChild(row);update();}});}}update();}})();
</script></body></html>"""


def _print_weight_report(
    report: dict[str, Any], *, radar: bool, json_path: str | None, html_path: str | None
) -> None:
    title = "Conflict Radar" if radar else "Weight Diff"
    print(f"Alter {title}: {report.get('schemaVersion', 'schema unknown')}")
    summary = report.get("summary", {})
    if isinstance(summary, dict):
        for key, value in summary.items():
            print(f"{key}: {_display_value(value)}")
    metric_key = "signConflictRate" if radar else "relativeL2Delta"
    for collection_key, heading in (
        ("layerRollups", "Layer roll-up"),
        ("componentRollups", "Component roll-up"),
    ):
        items = report.get(collection_key, [])
        if not isinstance(items, list) or not items:
            continue
        sorted_items = (
            sorted(
                items,
                key=lambda item: float(_metric_map(item).get(metric_key, 0) or 0),
                reverse=True,
            )
            if all(isinstance(item, dict) for item in items)
            else []
        )
        print(f"{heading} (top 10 by {metric_key}):")
        for item in sorted_items[:10]:
            metrics = _metric_map(item)
            if collection_key == "componentRollups":
                layer_index = item.get("layerIndex")
                layer_label = (
                    f"layer {layer_index}" if type(layer_index) is int else "global"
                )
                label = f"{layer_label} / component {item.get('component', 'unknown')}"
            else:
                label = f"layer {item.get('layerIndex', 'unknown')}"
            print(
                f"  {label}: {metric_key}={_display_value(metrics.get(metric_key))}; tensors={_display_value(item.get('tensorCount'))}"
            )
            if radar:
                print(
                    f"    active overlap={_display_value(metrics.get('activeOverlapFraction'))}; delta cosine={_display_value(metrics.get('deltaCosineSimilarity'))}; magnitude ratio={_display_value(metrics.get('magnitudeRatio'))}"
                )
                classification = metrics.get("classification")
                if classification:
                    print(f"    weight-geometry label={classification}")
    if not radar:
        resized = [
            item
            for item in _report_rows(report)
            if item.get("status") == "vocabResized"
        ]
        if resized:
            print("Vocabulary-resized tensors (shared prefix compared):")
            for item in resized:
                print(
                    f"  {item.get('name')}: base rows added={_display_value(item.get('addedRowsBase'))}; target rows added={_display_value(item.get('addedRowsTarget'))}"
                )
    else:
        labels: dict[str, int] = {}
        for item in _report_rows(report):
            label = _metric_map(item).get("classification")
            if isinstance(label, str):
                labels[label] = labels.get(label, 0) + 1
        if labels:
            print(
                "Weight-geometry heuristic labels: "
                + ", ".join(f"{key}={value}" for key, value in sorted(labels.items()))
            )
            print("These labels are not evidence of merge quality.")
    advisory = report.get("mergeAdvisory")
    if isinstance(advisory, dict):
        summary_text = advisory.get("summary")
        if isinstance(summary_text, str) and summary_text:
            print(f"Advisory: {summary_text}")
        recommendations = advisory.get("recommendations", [])
        if isinstance(recommendations, list):
            for item in recommendations[:10]:
                if isinstance(item, dict):
                    print(
                        "  "
                        + _display_value(item.get("kind"))
                        + ": "
                        + _display_value(item.get("explanation"))
                    )
    warnings = report.get("warnings", [])
    if isinstance(warnings, list) and warnings:
        print(f"Warnings ({len(warnings)}):")
        for warning in warnings[:20]:
            if isinstance(warning, dict):
                tensor_name = warning.get("tensorName")
                suffix = f" [{tensor_name}]" if isinstance(tensor_name, str) else ""
                print(
                    f"  {warning.get('code', 'warning')}{suffix}: {warning.get('message', '')}"
                )
    if json_path:
        print(f"JSON report: {Path(json_path).expanduser().resolve()}")
    if html_path:
        print(f"HTML report: {Path(html_path).expanduser().resolve()}")


def _run_weight_report(args: argparse.Namespace, *, radar: bool) -> int:
    _ensure_new_output_paths(args.out, args.html)
    options = {
        "layers": _parse_weight_layers(args.layers),
        "components": _parse_weight_components(args.components),
        "tensor_patterns": _collect_tensor_patterns(
            args.tensor_pattern, args.tensor_regex
        ),
        "include_heads": args.heads,
        "max_remote_bytes": args.max_remote_bytes,
        "noise_floor": args.noise_floor,
        "limits": {"maxMemoryBytes": args.max_working_memory_bytes},
    }
    from .conflict_radar import radar_checkpoints
    from .weight_diff import compare_checkpoints

    report = (
        radar_checkpoints(args.base, args.model_a, args.model_b, **options)
        if radar
        else compare_checkpoints(args.base, args.target, **options)
    )
    report = _sanitize_report_for_output(report)
    if args.out:
        _write_output(args.out, report)
    if args.html:
        _write_text_output(args.html, _render_report_html(report, radar=radar))
    if args.json:
        _emit(report, as_json=True)
    else:
        _print_weight_report(
            report, radar=radar, json_path=args.out, html_path=args.html
        )
    return 0


def _positive_bytes_arg(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive byte count") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive byte count")
    return value


def _working_memory_arg(raw: str) -> int:
    value = _positive_bytes_arg(raw)
    if value > _MAX_WEIGHT_DECODE_BYTES:
        raise argparse.ArgumentTypeError(
            f"must not exceed {_MAX_WEIGHT_DECODE_BYTES} bytes (256 MiB)"
        )
    return value


def _noise_floor_arg(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite, positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite, positive number")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alter-engine",
        description="Inspect local neural network files and run bounded CPU-only controlled experiments.",
        epilog=f"Example: alter model inspect ./model --json\nNative setup from the repository root: {_native_setup_command()}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"alter-engine {__version__}"
    )
    commands = parser.add_subparsers(dest="group", required=True)
    doctor = commands.add_parser(
        "doctor", help="Check Python backend availability and CPU-only native execution."
    )
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=lambda args: _doctor(as_json=args.json))

    model = commands.add_parser("model", help="Inspect or evaluate local model files.")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    inspect = model_commands.add_parser(
        "inspect", help="Validate and describe Safetensors model files."
    )
    inspect.add_argument("path")
    inspect.add_argument("--json", action="store_true")
    _add_common_model_limits(inspect)
    inspect.set_defaults(handler=_model_inspect)

    model_evaluate = model_commands.add_parser(
        "evaluate",
        help="Evaluate sequences or multiple-choice rows on a local GPT-2 checkpoint.",
        description=(
            "Evaluate a strict JSON request on local GPT-2-compatible Safetensors weights. "
            "Sequence mode reports teacher-forced token NLL and greedy exact match. "
            "Multiple-choice mode reports accuracy, ten-bin ECE, and multiclass Brier score. "
            "Execution is CPU-only and bounded by explicit example, token, memory, pass, and time limits."
        ),
    )
    model_evaluate.add_argument("path", help="Local GPT-2-compatible model directory.")
    model_evaluate.add_argument("--input", required=True, help="Strict evaluation JSON file; schemaVersion 1.0.")
    model_evaluate.add_argument("--output", help="Write the versioned summary to a new JSON file.")
    _add_common_model_limits(model_evaluate)
    model_evaluate.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"], help="Estimated CPU-memory ceiling (default: 32 GiB).")
    model_evaluate.add_argument("--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"], help="Maximum prompt plus target tokens (default: 1024).")
    model_evaluate.add_argument("--max-examples", type=int, default=DEFAULT_BUDGET["maxEvaluationExamples"], help="Maximum examples (default: 128).")
    model_evaluate.add_argument("--max-target-tokens", type=int, default=128, help="Maximum sequence target length (default: 128).")
    model_evaluate.add_argument("--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"], help="Maximum model forward passes (default: 256).")
    model_evaluate.add_argument("--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000, help="Maximum operation duration in seconds (default: 1800).")
    model_evaluate.add_argument("--json", action="store_true", help="Write the full versioned evaluation JSON to stdout.")
    model_evaluate.set_defaults(handler=_model_evaluate)

    metadata_inspect = commands.add_parser(
        "inspect",
        help="Read local config and Safetensors headers without loading tensor payloads.",
    )
    metadata_inspect.add_argument("path")
    metadata_inspect.add_argument("--json", action="store_true")
    _add_common_model_limits(metadata_inspect)
    metadata_inspect.set_defaults(handler=_metadata_inspect)

    diff = commands.add_parser(
        "diff",
        help="Compare selected checkpoint tensor weights with bounded CPU memory.",
        description=(
            "Compare selected checkpoint tensor weights with bounded CPU memory. "
            "Per-tensor shapeMismatch rows are reported and do not force a failing exit code."
        ),
        epilog=(
            "Exit codes: 0 analysis completed (including per-tensor shapeMismatch rows); "
            "2 invalid input or request-level data; 3 configured size, memory, or time limit exceeded; "
            "4 remote fetch or range failure."
        ),
    )
    diff.add_argument(
        "base",
        help="Base checkpoint file, model directory, or explicit HTTP(S) Safetensors/index URL.",
    )
    diff.add_argument(
        "target",
        help="Target checkpoint file, model directory, or explicit HTTP(S) Safetensors/index URL.",
    )
    diff.add_argument(
        "--json",
        action="store_true",
        help="Print the versioned WeightDiffReport JSON to stdout.",
    )
    diff.add_argument(
        "--out",
        help="Write the versioned JSON report to a new file; existing files are never overwritten.",
    )
    diff.add_argument(
        "--html",
        help="Write a self-contained HTML report with inline SVG and a sortable/filterable table.",
    )
    diff.add_argument(
        "--layers",
        action="append",
        help="Comma-separated zero-based layers (repeatable), e.g. 0,14,31.",
    )
    diff.add_argument(
        "--component",
        dest="components",
        action="append",
        help="Canonical component names (repeatable/comma-separated); attn and mlp aliases expand to their canonical components.",
    )
    diff.add_argument(
        "--tensor-pattern",
        action="append",
        help="Tensor-name glob; repeat to select multiple patterns.",
    )
    diff.add_argument(
        "--tensor-regex",
        action="append",
        help="Tensor-name regular expression; repeat to select multiple patterns (10 ms per-name search timeout).",
    )
    diff.add_argument(
        "--heads",
        action="store_true",
        help="Include per-head slices when model metadata provides a safe layout.",
    )
    diff.add_argument(
        "--max-remote-bytes",
        type=_positive_bytes_arg,
        help="Maximum network bytes for this operation (positive byte count).",
    )
    diff.add_argument(
        "--max-working-memory-bytes",
        type=_working_memory_arg,
        default=_MAX_WEIGHT_DECODE_BYTES,
        help="Decoded working-memory ceiling; may be lowered but cannot exceed 268435456 bytes (256 MiB).",
    )
    diff.add_argument(
        "--noise-floor",
        type=_noise_floor_arg,
        help="Explicit finite, positive absolute weight-delta threshold.",
    )
    diff.set_defaults(handler=lambda args: _run_weight_report(args, radar=False))

    radar = commands.add_parser(
        "radar",
        help="Compare two checkpoint deltas against a base using CPU-only weight geometry.",
        description=(
            "Compare two checkpoint deltas against a base using CPU-only weight geometry. "
            "Per-tensor shapeMismatch rows are reported and do not force a failing exit code."
        ),
        epilog=(
            "Exit codes: 0 analysis completed (including per-tensor shapeMismatch rows); "
            "2 invalid input or request-level data; 3 configured size, memory, or time limit exceeded; "
            "4 remote fetch or range failure."
        ),
    )
    radar.add_argument(
        "base",
        help="Base checkpoint file, model directory, or explicit HTTP(S) Safetensors/index URL.",
    )
    radar.add_argument(
        "model_a",
        help="First candidate checkpoint file, model directory, or HTTP(S) URL.",
    )
    radar.add_argument(
        "model_b",
        help="Second candidate checkpoint file, model directory, or HTTP(S) URL.",
    )
    radar.add_argument(
        "--json",
        action="store_true",
        help="Print the versioned ConflictRadarReport JSON to stdout.",
    )
    radar.add_argument(
        "--out",
        help="Write the versioned JSON report to a new file; existing files are never overwritten.",
    )
    radar.add_argument(
        "--html",
        help="Write a self-contained HTML report with inline SVG and a sortable/filterable table.",
    )
    radar.add_argument(
        "--layers",
        action="append",
        help="Comma-separated zero-based layers (repeatable), e.g. 0,14,31.",
    )
    radar.add_argument(
        "--component",
        dest="components",
        action="append",
        help="Canonical component names (repeatable/comma-separated); attn and mlp aliases expand to their canonical components.",
    )
    radar.add_argument(
        "--tensor-pattern",
        action="append",
        help="Tensor-name glob; repeat to select multiple patterns.",
    )
    radar.add_argument(
        "--tensor-regex",
        action="append",
        help="Tensor-name regular expression; repeat to select multiple patterns (10 ms per-name search timeout).",
    )
    radar.add_argument(
        "--heads",
        action="store_true",
        help="Include per-head slices when model metadata provides a safe layout.",
    )
    radar.add_argument(
        "--max-remote-bytes",
        type=_positive_bytes_arg,
        help="Maximum network bytes for this operation (positive byte count).",
    )
    radar.add_argument(
        "--max-working-memory-bytes",
        type=_working_memory_arg,
        default=_MAX_WEIGHT_DECODE_BYTES,
        help="Decoded working-memory ceiling; may be lowered but cannot exceed 268435456 bytes (256 MiB).",
    )
    radar.add_argument(
        "--noise-floor",
        type=_noise_floor_arg,
        help="Explicit finite, positive absolute weight-delta threshold.",
    )
    radar.set_defaults(handler=lambda args: _run_weight_report(args, radar=True))

    tensors = model_commands.add_parser("tensors", help="List bounded tensor metadata.")
    tensors.add_argument("path")
    tensors.add_argument("--name")
    tensors.add_argument("--layer", type=int)
    tensors.add_argument("--component", choices=("attn", "mlp"))
    tensors.add_argument("--dtype")
    tensors.add_argument("--limit", type=int, default=200)
    tensors.add_argument("--json", action="store_true")
    _add_common_model_limits(tensors)
    tensors.set_defaults(handler=_model_tensors)

    stats = model_commands.add_parser(
        "stats", help="Calculate bounded tensor statistics."
    )
    stats.add_argument("path")
    stats.add_argument("--tensor", required=True)
    stats.add_argument("--max-elements", type=int, default=1_000_000)
    stats.add_argument("--seed", type=int, default=0)
    stats.add_argument("--json", action="store_true")
    _add_common_model_limits(stats)
    stats.set_defaults(handler=_model_stats)

    experiment = commands.add_parser(
        "experiment", help="Run and validate CPU-only native controlled experiments."
    )
    experiment_commands = experiment.add_subparsers(
        dest="experiment_command", required=True
    )
    run = experiment_commands.add_parser(
        "run", help="Compare baseline and one intervention on identical examples."
    )
    run.add_argument("path")
    run.add_argument("--evaluation", help="JSON file with metric and examples fields.")
    run.add_argument("--prompt")
    run.add_argument("--target-token")
    run.add_argument(
        "--intervention",
        choices=(
            "mlp-channel-ablation",
            "attention-head-ablation",
            "layer-contribution-ablation",
            "activation-scaling",
            "weight-masking",
        ),
        required=True,
    )
    run.add_argument(
        "--metric",
        choices=(
            "target-token-probability",
            "logit-difference",
            "cross-entropy",
            "perplexity",
        ),
    )
    run.add_argument(
        "--negative-token",
        help="Negative token text for --metric logit-difference; must encode to one token.",
    )
    run.add_argument("--layer", type=int)
    run.add_argument("--channel", type=int)
    run.add_argument("--head", type=int)
    run.add_argument("--component", choices=("attn", "mlp"))
    run.add_argument("--scale", type=float)
    run.add_argument(
        "--tensor",
        help="Supported parameter name for weight-masking (manifest name or transformer-prefixed alias).",
    )
    run.add_argument(
        "--flat-index",
        type=int,
        help="One flattened weight element to mask temporarily.",
    )
    run.add_argument(
        "--mask-value",
        type=float,
        help="Replacement value for weight-masking (default: zero; range: -100 to 100).",
    )
    run.add_argument("--token-positions", type=int, nargs="+")
    run.add_argument(
        "--output", help="Write a portable experiment artifact to a new file."
    )
    run.add_argument("--device", choices=("cpu",), default="cpu", help="Native execution is CPU-only.")
    run.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    run.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    run.add_argument("--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"])
    run.add_argument("--max-examples", type=int, default=DEFAULT_BUDGET["maxEvaluationExamples"])
    run.add_argument("--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"])
    run.add_argument("--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000)
    run.add_argument("--json", action="store_true")
    run.set_defaults(handler=_experiment_run)

    patch = experiment_commands.add_parser("patch", help="Patch an explicitly aligned activation from one prompt into another.")
    patch.add_argument("path")
    patch.add_argument("--reference-prompt", required=True)
    patch.add_argument("--comparison-prompt", required=True)
    patch.add_argument("--target-token", required=True)
    patch.add_argument("--metric", choices=("target-token-probability", "logit-difference", "cross-entropy", "perplexity"), default="target-token-probability")
    patch.add_argument("--negative-token", help="Negative token for logit-difference.")
    patch.add_argument("--layer", type=int, required=True)
    patch.add_argument("--location", choices=SUPPORTED_LOCATIONS, required=True)
    patch.add_argument("--source-positions", type=int, nargs="+", required=True)
    patch.add_argument("--destination-positions", type=int, nargs="+", required=True)
    patch.add_argument(
        "--output", help="Write a versioned activation-patch result to a new file."
    )
    patch.add_argument("--device", choices=("cpu",), default="cpu", help="Native execution is CPU-only.")
    patch.add_argument(
        "--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"]
    )
    patch.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    patch.add_argument(
        "--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"]
    )
    patch.add_argument(
        "--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"]
    )
    patch.add_argument(
        "--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000
    )
    patch.add_argument("--json", action="store_true")
    patch.set_defaults(handler=_experiment_patch)

    dataset = experiment_commands.add_parser(
        "dataset", help="Run one bounded intervention over a local JSONL dataset."
    )
    dataset.add_argument("path")
    dataset.add_argument(
        "--dataset",
        required=True,
        help="JSONL rows with id, prompt, target, and optional alternative/metadata.",
    )
    dataset.add_argument(
        "--intervention",
        choices=(
            "mlp-channel-ablation",
            "attention-head-ablation",
            "layer-contribution-ablation",
            "activation-scaling",
            "weight-masking",
        ),
        required=True,
    )
    dataset.add_argument(
        "--metric",
        choices=(
            "target-token-probability",
            "logit-difference",
            "cross-entropy",
            "perplexity",
        ),
        default="target-token-probability",
    )
    dataset.add_argument(
        "--negative-token", help="Fallback negative token when rows omit alternative."
    )
    dataset.add_argument("--layer", type=int)
    dataset.add_argument("--channel", type=int)
    dataset.add_argument("--head", type=int)
    dataset.add_argument("--component", choices=("attn", "mlp"))
    dataset.add_argument("--scale", type=float)
    dataset.add_argument("--tensor")
    dataset.add_argument("--flat-index", type=int)
    dataset.add_argument("--mask-value", type=float)
    dataset.add_argument("--token-positions", type=int, nargs="+")
    dataset.add_argument("--bootstrap-samples", type=int, default=0)
    dataset.add_argument("--seed", type=int, default=0)
    dataset.add_argument("--output")
    dataset.add_argument("--device", choices=("cpu",), default="cpu", help="Native execution is CPU-only.")
    dataset.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    dataset.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    dataset.add_argument("--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"])
    dataset.add_argument("--max-examples", type=int, default=DEFAULT_BUDGET["maxEvaluationExamples"])
    dataset.add_argument("--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"])
    dataset.add_argument("--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000)
    dataset.add_argument("--json", action="store_true")
    dataset.set_defaults(handler=_experiment_dataset)

    scan = experiment_commands.add_parser("scan", help="Run a bounded ablation-based component importance scan.")
    scan.add_argument("path")
    scan.add_argument("--evaluation", required=True, help="JSON file with metric and examples fields.")
    scan.add_argument("--component", choices=("mlp-channel", "attention-head", "layer-contribution"), required=True)
    scan.add_argument("--layer", type=int, help="Limit candidate generation to one model layer.")
    scan.add_argument("--max-components", type=int, default=16)
    scan.add_argument("--output", help="Write the scan result to a new JSON file.")
    scan.add_argument("--device", choices=("cpu",), default="cpu", help="Native execution is CPU-only.")
    scan.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    scan.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    scan.add_argument("--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"])
    scan.add_argument("--max-examples", type=int, default=DEFAULT_BUDGET["maxEvaluationExamples"])
    scan.add_argument("--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"])
    scan.add_argument("--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000)
    scan.add_argument("--json", action="store_true")
    scan.set_defaults(handler=_experiment_scan)

    optimize = experiment_commands.add_parser(
        "optimize",
        help="Search bounded GPT-2 interventions on development data and gate the final stack once on held-out data.",
    )
    optimize.add_argument("path", help="Local GPT-2-compatible Safetensors model directory.")
    optimize.add_argument("--request", required=True, help="Bounded JSON request with development and held-out EvaluationSet payloads.")
    optimize.add_argument("--output", help="Write the same result JSON to a new file.")
    optimize.add_argument("--export-checkpoint", help="Export the accepted runtime intervention stack as a new GPT-2 Safetensors checkpoint with tokenizer files.")
    optimize.add_argument("--export-id", help="Optional export request identifier to bind to checkpoint history.")
    optimize.add_argument("--device", choices=("cpu",), default="cpu", help="Native optimization is CPU-only.")
    optimize.add_argument("--json", action="store_true", help="Write a structured {result: ...} envelope.")
    optimize.set_defaults(handler=_experiment_optimize)

    export_checkpoint = experiment_commands.add_parser(
        "export-checkpoint",
        help="Export and verify a checkpoint from an accepted GPT-2 optimization result, with a reversible history sidecar.",
    )
    export_checkpoint.add_argument("path", help="Local GPT-2-compatible Safetensors model directory used by the optimization.")
    export_checkpoint.add_argument("--request", required=True, help="Exact OptimizationRequest v1 JSON file used by the optimization.")
    export_checkpoint.add_argument("--result", required=True, help="Exact accepted OptimizationResult v1 JSON file.")
    export_checkpoint.add_argument("--destination", required=True, help="New checkpoint directory; the matching history sidecar must also be absent.")
    export_checkpoint.add_argument("--export-id", help="Export request identifier from the queued MCP export request.")
    export_checkpoint.add_argument("--json", action="store_true", help="Write the versioned CheckpointExportResult v1 object.")
    export_checkpoint.set_defaults(handler=_experiment_export_checkpoint)

    restore_original = experiment_commands.add_parser(
        "restore-original",
        help="Restore a byte-verified original GPT-2 checkpoint from the source model bound by an optimized checkpoint history.",
    )
    restore_original.add_argument("original", help="Local original checkpoint directory recorded by the export history.")
    restore_original.add_argument("--exported", required=True, help="Optimized checkpoint directory with its adjacent .alter-history.v1.json sidecar.")
    restore_original.add_argument("--destination", required=True, help="New directory where the original checkpoint will be restored.")
    restore_original.add_argument("--json", action="store_true", help="Write the versioned checkpoint restore result.")
    restore_original.set_defaults(handler=_experiment_restore_original)

    verify = experiment_commands.add_parser("verify", help="Validate a saved experiment artifact.")
    verify.add_argument("artifact")
    verify.add_argument("--json", action="store_true")
    verify.set_defaults(handler=_experiment_verify)

    compare = experiment_commands.add_parser("compare", help="Compare completed artifact measurements for one model.")
    compare.add_argument("baseline")
    compare.add_argument("modified")
    compare.add_argument("--json", action="store_true")
    compare.set_defaults(handler=_experiment_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args: argparse.Namespace | None = None
    try:
        args = parser.parse_args(argv)
        return args.handler(args)
    except EngineError as exc:
        is_weight_report = args is not None and args.group in {"diff", "radar"}
        error = (
            _sanitize_report_for_output(exc.to_dict())
            if is_weight_report
            else exc.to_dict()
        )
        payload = {"error": error}
        if "--json" in (argv if argv is not None else sys.argv[1:]):
            print(_dump(payload), file=sys.stderr)
        else:
            print(f"alter: {error['code']}: {error['message']}", file=sys.stderr)
            if error.get("details"):
                print(_dump(error["details"]), file=sys.stderr)
        if is_weight_report:
            if exc.code in {"INVALID_REQUEST", "MODEL_INVALID", "TENSOR_INVALID"}:
                return 2
            if exc.code in {"MODEL_TOO_LARGE", "OPERATION_TIMEOUT"}:
                return 3
            if exc.code == "REMOTE_FETCH_FAILED":
                return 4
        return 2 if exc.code == "INVALID_REQUEST" else 1
    except KeyboardInterrupt:
        print("alter: EXPERIMENT_CANCELLED: interrupted by user", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
