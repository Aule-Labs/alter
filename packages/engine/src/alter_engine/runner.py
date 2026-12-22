"""Versioned, local-only JSON-lines interface for native Alter operations.

The runner uses stdio instead of opening a listener. Model paths are local,
and the underlying Transformers loaders are instructed to use local files only
with remote model code disabled.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .errors import EngineError
from .experiments import (
    DEFAULT_BUDGET,
    run_activation_patch,
    run_experiment,
)
from .runtime_limits import load_runtime_limits
from .safetensors import _safe_model_files, inspect_model

PROTOCOL_VERSION = "1.0"
_RUNTIME_LIMITS = load_runtime_limits()
MAX_REQUEST_BYTES = int(_RUNTIME_LIMITS["maxRequestBytes"])
MAX_OPERATION_MS = int(_RUNTIME_LIMITS["maxOperationMs"])
HASH_CHUNK_BYTES = 1024 * 1024


def _error(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


def _model_path(request: Mapping[str, Any]) -> str:
    value = request.get("modelPath")
    if not isinstance(value, str) or not value.strip():
        raise _error("INVALID_REQUEST", "modelPath must be a non-empty local path.")
    if value.strip().lower().startswith(("http://", "https://")):
        raise _error("INVALID_REQUEST", "The native runner accepts local model paths only; remote model URLs are not fetched.")
    return value


def _sha256_file(path: Path, *, deadline_monotonic: float | None = None) -> str:
    """Hash a stable regular file without reading it all into memory."""

    before = path.stat()
    digest = hashlib.sha256()
    read_bytes = 0
    with path.open("rb") as stream:
        while True:
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise _error("EXPERIMENT_TIMEOUT", "Native runner exceeded its shared operation deadline while hashing model files.")
            chunk = stream.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            read_bytes += len(chunk)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns or read_bytes != before.st_size:
        raise _error("MODEL_INVALID", "A model file changed while its identity hash was being computed.", file=path.name)
    return digest.hexdigest()


def _model_identity(model_path: str, max_model_bytes: int, *, started: float, operation_budget_ms: int) -> dict[str, Any]:
    files = _safe_model_files(
        model_path,
        max_model_bytes,
        max_config_bytes=int(_RUNTIME_LIMITS["maxConfigJsonBytes"]),
    )
    manifest = inspect_model(
        model_path,
        max_model_bytes=max_model_bytes,
        max_header_bytes=int(_RUNTIME_LIMITS["maxHeaderBytes"]),
        max_total_header_bytes=int(_RUNTIME_LIMITS["maxTotalHeaderBytes"]),
        max_config_bytes=int(_RUNTIME_LIMITS["maxConfigJsonBytes"]),
    )
    deadline = started + _remaining_operation_ms(started, operation_budget_ms) / 1000
    root = files.root
    items: list[dict[str, str]] = []
    for path in files.shards:
        items.append({
            "file": path.relative_to(root).as_posix() if root.is_dir() else path.name,
            "sha256": _sha256_file(path, deadline_monotonic=deadline),
        })
    if root.is_dir():
        config_path = root / "config.json"
        if config_path.is_file():
            items.append({"file": "config.json", "sha256": _sha256_file(config_path, deadline_monotonic=deadline)})
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            items.append({"file": index_path.name, "sha256": _sha256_file(index_path, deadline_monotonic=deadline)})
    after_hash = inspect_model(
        model_path,
        max_model_bytes=max_model_bytes,
        max_header_bytes=int(_RUNTIME_LIMITS["maxHeaderBytes"]),
        max_total_header_bytes=int(_RUNTIME_LIMITS["maxTotalHeaderBytes"]),
        max_config_bytes=int(_RUNTIME_LIMITS["maxConfigJsonBytes"]),
    )
    if manifest.get("fingerprint") != after_hash.get("fingerprint"):
        raise _error("MODEL_INVALID", "Model metadata changed while file identities were being computed.")
    return {"files": items, "manifestFingerprint": manifest.get("fingerprint"), "manifest": manifest}


def _remaining_operation_ms(started: float, requested_ms: int = DEFAULT_BUDGET["maxOperationMs"]) -> int:
    deadline_ms = min(MAX_OPERATION_MS, requested_ms)
    remaining = deadline_ms - int((time.monotonic() - started) * 1000)
    if remaining <= 0:
        raise _error(
            "EXPERIMENT_TIMEOUT",
            "Native runner operation exceeded the shared maxOperationMs limit.",
            elapsedMs=round((time.monotonic() - started) * 1000),
            maxOperationMs=deadline_ms,
        )
    return remaining


def _bound_experiment_spec(spec: dict[str, Any], started: float) -> dict[str, Any]:
    resource_budget = spec.get("resourceBudget")
    if resource_budget is None:
        budget: dict[str, Any] = {}
    elif isinstance(resource_budget, dict):
        budget = dict(resource_budget)
    else:
        # Preserve the engine's established validation error for malformed budgets.
        return spec
    requested = budget.get("maxOperationMs", DEFAULT_BUDGET["maxOperationMs"])
    if type(requested) is not int or requested <= 0:
        # Preserve the engine's established validation error for malformed budgets.
        return spec
    budget["maxOperationMs"] = _remaining_operation_ms(started, requested)
    bounded = dict(spec)
    bounded["resourceBudget"] = budget
    return bounded


def _requested_operation_ms(operation: str, request: Mapping[str, Any]) -> int:
    if operation == "inspect-model":
        return MAX_OPERATION_MS
    spec = request.get("spec")
    if not isinstance(spec, dict):
        return MAX_OPERATION_MS
    resource_budget = spec.get("resourceBudget")
    if not isinstance(resource_budget, dict):
        return MAX_OPERATION_MS
    requested = resource_budget.get("maxOperationMs", DEFAULT_BUDGET["maxOperationMs"])
    return min(MAX_OPERATION_MS, requested) if type(requested) is int and requested > 0 else MAX_OPERATION_MS


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _request_id(request: Mapping[str, Any]) -> str | None:
    value = request.get("requestId")
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 128:
        raise _error("INVALID_REQUEST", "requestId must be a non-empty string of at most 128 characters.")
    return value


def handle_request(request: Any) -> dict[str, Any]:
    """Handle one versioned JSON request and return one JSON-ready response."""

    started = time.monotonic()
    if not isinstance(request, dict):
        raise _error("INVALID_REQUEST", "Each JSON-lines request must be an object.")
    request_id = _request_id(request)
    if request.get("protocolVersion") != PROTOCOL_VERSION:
        raise _error("PROTOCOL_VERSION_UNSUPPORTED", "protocolVersion must be `1.0`.", received=request.get("protocolVersion"))
    operation = request.get("operation")
    if operation not in {"inspect-model", "run-experiment", "activation-patch"}:
        raise _error("OPERATION_UNSUPPORTED", "operation must be inspect-model, run-experiment, or activation-patch.", operation=operation)
    model_path = _model_path(request)
    max_model_bytes = request.get("maxModelBytes", DEFAULT_BUDGET["maxModelBytes"])
    if type(max_model_bytes) is not int or max_model_bytes <= 0:
        raise _error("INVALID_REQUEST", "maxModelBytes must be a positive integer.")

    spec: dict[str, Any] | None = None
    device_name = "cpu"
    if operation != "inspect-model":
        provided_spec = request.get("spec")
        if not isinstance(provided_spec, dict):
            raise _error("INVALID_REQUEST", "spec must be an object for experiment operations.")
        spec = provided_spec
        requested_device = request.get("device", "cpu")
        if not isinstance(requested_device, str):
            raise _error("INVALID_REQUEST", "device must be a string.")
        device_name = requested_device
    operation_budget_ms = _requested_operation_ms(operation, request)
    identity = _model_identity(model_path, max_model_bytes, started=started, operation_budget_ms=operation_budget_ms)
    _remaining_operation_ms(started, operation_budget_ms)
    if operation == "inspect-model":
        result = identity["manifest"]
    else:
        assert spec is not None
        bounded_spec = _bound_experiment_spec(spec, started)
        if operation == "run-experiment":
            result = run_experiment(bounded_spec, model_path=model_path, device_name=device_name, include_runtime_metadata=True)
        else:
            result = run_activation_patch(bounded_spec, model_path=model_path, device_name=device_name, include_runtime_metadata=True)
    _remaining_operation_ms(started, operation_budget_ms)

    execution_runtime = result.get("runtime", {}) if isinstance(result, dict) else {}

    response: dict[str, Any] = {
        "protocolVersion": PROTOCOL_VERSION,
        "ok": True,
        "operation": operation,
        "runtime": {
            "engineVersion": __version__,
            "pythonVersion": platform.python_version(),
            "requestedDevice": request.get("device", "cpu"),
            "actualDevices": execution_runtime.get("actualDevices", []),
            "computeDtype": execution_runtime.get("computeDtype"),
            "parameterDtypes": execution_runtime.get("parameterDtypes", []),
            "libraryVersions": {
                "torch": _version("torch"),
                "transformers": _version("transformers"),
                "safetensors": _version("safetensors"),
            },
            "modelFiles": identity["files"],
            "manifestFingerprint": identity["manifestFingerprint"],
        },
        "result": result,
    }
    if request_id is not None:
        response["requestId"] = request_id
    return response


def _error_response(error: EngineError, request_id: str | None = None) -> dict[str, Any]:
    response: dict[str, Any] = {
        "protocolVersion": PROTOCOL_VERSION,
        "ok": False,
        "error": {"code": error.code, "message": error.message, "details": error.details},
    }
    if request_id:
        response["requestId"] = request_id
    return response


def serve_json_lines(input_stream: TextIO, output_stream: TextIO) -> int:
    """Process independent JSON requests from stdin and emit one response per line."""

    line_number = 0
    while True:
        line = input_stream.readline(MAX_REQUEST_BYTES + 1)
        if line == "":
            break
        line_number += 1
        is_over_limit = len(line.encode("utf-8")) > MAX_REQUEST_BYTES
        if is_over_limit:
            response = _error_response(_error("INVALID_REQUEST", "JSON-lines request exceeds the 256 KiB protocol limit.", lineNumber=line_number))
            output_stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            output_stream.flush()
            if not line.endswith("\n"):
                # Once a bounded read proves the request is oversized, do not drain
                # an attacker-controlled stream waiting for its newline. Stop this
                # stdio session because the remaining bytes cannot be resynchronized.
                return 0
            continue
        else:
            request_id: str | None = None
            try:
                value = json.loads(line)
                if isinstance(value, dict) and isinstance(value.get("requestId"), str):
                    request_id = value["requestId"][:128]
                response = handle_request(value)
            except json.JSONDecodeError as exc:
                response = _error_response(_error("INVALID_REQUEST", "Request line is not valid JSON.", lineNumber=line_number, column=exc.colno), request_id)
            except EngineError as exc:
                response = _error_response(exc, request_id)
            except Exception as exc:  # noqa: BLE001 - isolate a request so later JSON-lines can continue
                response = _error_response(_error("INTERNAL_ERROR", "Request failed in the local runner.", reason=str(exc)), request_id)
        output_stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        output_stream.flush()
    return 0


def main() -> int:
    """Run the local JSON-lines protocol over standard input and output."""

    return serve_json_lines(sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
