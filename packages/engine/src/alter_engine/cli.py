from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from .adapters import capability_report
from .errors import EngineError
from .experiments import (
    DEFAULT_BUDGET,
    MAX_SAFE_INTEGER,
    create_artifact,
    run_activation_patch,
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
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
    except ImportError:
        torch_version = None
        cuda_available = False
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
        "modelFormats": ["safetensors", "Hugging Face model directory with Safetensors weights"],
        "architectures": ["GPT-2 compatible causal language models"],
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
        print(f"CUDA usable by PyTorch: {'yes' if cuda_available else 'no'}")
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
        "maxGpuBytes": args.max_gpu_memory,
        "maxContextTokens": args.max_context,
        "maxEvaluationExamples": args.max_examples,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    spec = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cuda" if args.device == "cuda" else "pytorch-cpu",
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
        "maxGpuBytes": args.max_gpu_memory,
        "maxContextTokens": args.max_context,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    spec = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cuda" if args.device == "cuda" else "pytorch-cpu",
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
        "maxGpuBytes": args.max_gpu_memory,
        "maxContextTokens": args.max_context,
        "maxEvaluationExamples": args.max_examples,
        "maxForwardPasses": args.max_forward_passes,
        "maxOperationMs": args.timeout * 1000,
    }
    request = {
        "schemaVersion": "1.0",
        "experimentId": str(uuid.uuid4()),
        "modelId": manifest["modelId"],
        "backend": "pytorch-cuda" if args.device == "cuda" else "pytorch-cpu",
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
        "maxGpuBytes": args.max_gpu_memory,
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
        "backend": "pytorch-cuda" if args.device == "cuda" else "pytorch-cpu",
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alter-engine",
        description="Inspect local neural network files and run bounded controlled experiments.",
        epilog=f"Example: alter model inspect ./model --json\nNative setup from the repository root: {_native_setup_command()}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"alter-engine {__version__}")
    commands = parser.add_subparsers(dest="group", required=True)
    doctor = commands.add_parser("doctor", help="Check Python backend availability and usable compute devices.")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(handler=lambda args: _doctor(as_json=args.json))

    model = commands.add_parser("model", help="Inspect local model files.")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    inspect = model_commands.add_parser("inspect", help="Validate and describe Safetensors model files.")
    inspect.add_argument("path")
    inspect.add_argument("--json", action="store_true")
    _add_common_model_limits(inspect)
    inspect.set_defaults(handler=_model_inspect)

    metadata_inspect = commands.add_parser("inspect", help="Read local config and Safetensors headers without loading tensor payloads.")
    metadata_inspect.add_argument("path")
    metadata_inspect.add_argument("--json", action="store_true")
    _add_common_model_limits(metadata_inspect)
    metadata_inspect.set_defaults(handler=_metadata_inspect)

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

    stats = model_commands.add_parser("stats", help="Calculate bounded tensor statistics.")
    stats.add_argument("path")
    stats.add_argument("--tensor", required=True)
    stats.add_argument("--max-elements", type=int, default=1_000_000)
    stats.add_argument("--seed", type=int, default=0)
    stats.add_argument("--json", action="store_true")
    _add_common_model_limits(stats)
    stats.set_defaults(handler=_model_stats)

    experiment = commands.add_parser("experiment", help="Run and validate native controlled experiments.")
    experiment_commands = experiment.add_subparsers(dest="experiment_command", required=True)
    run = experiment_commands.add_parser("run", help="Compare baseline and one intervention on identical examples.")
    run.add_argument("path")
    run.add_argument("--evaluation", help="JSON file with metric and examples fields.")
    run.add_argument("--prompt")
    run.add_argument("--target-token")
    run.add_argument("--intervention", choices=("mlp-channel-ablation", "attention-head-ablation", "layer-contribution-ablation", "activation-scaling", "weight-masking"), required=True)
    run.add_argument("--metric", choices=("target-token-probability", "logit-difference", "cross-entropy", "perplexity"))
    run.add_argument("--negative-token", help="Negative token text for --metric logit-difference; must encode to one token.")
    run.add_argument("--layer", type=int)
    run.add_argument("--channel", type=int)
    run.add_argument("--head", type=int)
    run.add_argument("--component", choices=("attn", "mlp"))
    run.add_argument("--scale", type=float)
    run.add_argument("--tensor", help="Supported parameter name for weight-masking (manifest name or transformer-prefixed alias).")
    run.add_argument("--flat-index", type=int, help="One flattened weight element to mask temporarily.")
    run.add_argument("--mask-value", type=float, help="Replacement value for weight-masking (default: zero; range: -100 to 100).")
    run.add_argument("--token-positions", type=int, nargs="+")
    run.add_argument("--output", help="Write a portable experiment artifact to a new file.")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    run.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    run.add_argument("--max-gpu-memory", type=int, default=DEFAULT_BUDGET["maxGpuBytes"])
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
    patch.add_argument("--output", help="Write a versioned activation-patch result to a new file.")
    patch.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    patch.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    patch.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    patch.add_argument("--max-gpu-memory", type=int, default=DEFAULT_BUDGET["maxGpuBytes"])
    patch.add_argument("--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"])
    patch.add_argument("--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"])
    patch.add_argument("--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000)
    patch.add_argument("--json", action="store_true")
    patch.set_defaults(handler=_experiment_patch)

    dataset = experiment_commands.add_parser("dataset", help="Run one bounded intervention over a local JSONL dataset.")
    dataset.add_argument("path")
    dataset.add_argument("--dataset", required=True, help="JSONL rows with id, prompt, target, and optional alternative/metadata.")
    dataset.add_argument("--intervention", choices=("mlp-channel-ablation", "attention-head-ablation", "layer-contribution-ablation", "activation-scaling", "weight-masking"), required=True)
    dataset.add_argument("--metric", choices=("target-token-probability", "logit-difference", "cross-entropy", "perplexity"), default="target-token-probability")
    dataset.add_argument("--negative-token", help="Fallback negative token when rows omit alternative.")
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
    dataset.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    dataset.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    dataset.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    dataset.add_argument("--max-gpu-memory", type=int, default=DEFAULT_BUDGET["maxGpuBytes"])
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
    scan.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scan.add_argument("--max-model-bytes", type=int, default=DEFAULT_BUDGET["maxModelBytes"])
    scan.add_argument("--max-memory", type=int, default=DEFAULT_BUDGET["maxCpuBytes"])
    scan.add_argument("--max-gpu-memory", type=int, default=DEFAULT_BUDGET["maxGpuBytes"])
    scan.add_argument("--max-context", type=int, default=DEFAULT_BUDGET["maxContextTokens"])
    scan.add_argument("--max-examples", type=int, default=DEFAULT_BUDGET["maxEvaluationExamples"])
    scan.add_argument("--max-forward-passes", type=int, default=DEFAULT_BUDGET["maxForwardPasses"])
    scan.add_argument("--timeout", type=int, default=DEFAULT_BUDGET["maxOperationMs"] // 1000)
    scan.add_argument("--json", action="store_true")
    scan.set_defaults(handler=_experiment_scan)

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
    try:
        args = parser.parse_args(argv)
        return args.handler(args)
    except EngineError as exc:
        payload = {"error": exc.to_dict()}
        if "--json" in (argv if argv is not None else sys.argv[1:]):
            print(_dump(payload), file=sys.stderr)
        else:
            print(f"alter: {exc.code}: {exc.message}", file=sys.stderr)
            if exc.details:
                print(_dump(exc.details), file=sys.stderr)
        return 2 if exc.code == "INVALID_REQUEST" else 1
    except KeyboardInterrupt:
        print("alter: EXPERIMENT_CANCELLED: interrupted by user", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
