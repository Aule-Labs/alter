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
from .safetensors import _safe_model_files, inspect_model

PROTOCOL_VERSION = "1.0"
MAX_REQUEST_BYTES = 1024 * 1024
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


def _sha256_file(path: Path) -> str:
    """Hash a stable regular file without reading it all into memory."""

    before = path.stat()
    digest = hashlib.sha256()
    read_bytes = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            read_bytes += len(chunk)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns or read_bytes != before.st_size:
        raise _error("MODEL_INVALID", "A model file changed while its identity hash was being computed.", file=path.name)
    return digest.hexdigest()


def _model_identity(model_path: str, max_model_bytes: int) -> dict[str, Any]:
    files = _safe_model_files(model_path, max_model_bytes)
    root = files.root
    items: list[dict[str, str]] = []
    for path in files.shards:
        items.append({"file": path.relative_to(root).as_posix() if root.is_dir() else path.name, "sha256": _sha256_file(path)})
    if root.is_dir():
        config_path = root / "config.json"
        if config_path.is_file():
            items.append({"file": "config.json", "sha256": _sha256_file(config_path)})
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            items.append({"file": index_path.name, "sha256": _sha256_file(index_path)})
    return {"files": items, "manifestFingerprint": inspect_model(model_path, max_model_bytes=max_model_bytes).get("fingerprint")}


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

    identity = _model_identity(model_path, max_model_bytes)
    if operation == "inspect-model":
        result = inspect_model(model_path, max_model_bytes=max_model_bytes)
    else:
        spec = request.get("spec")
        if not isinstance(spec, dict):
            raise _error("INVALID_REQUEST", "spec must be an object for experiment operations.")
        device_name = request.get("device", "cpu")
        if not isinstance(device_name, str):
            raise _error("INVALID_REQUEST", "device must be a string.")
        if operation == "run-experiment":
            result = run_experiment(spec, model_path=model_path, device_name=device_name, include_runtime_metadata=True)
        else:
            result = run_activation_patch(spec, model_path=model_path, device_name=device_name, include_runtime_metadata=True)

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
            while line and not line.endswith("\n"):
                line = input_stream.readline(MAX_REQUEST_BYTES + 1)
            response = _error_response(_error("INVALID_REQUEST", "JSON-lines request exceeds the 1 MiB protocol limit.", lineNumber=line_number))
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
