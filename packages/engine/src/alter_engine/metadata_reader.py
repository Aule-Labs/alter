"""Tier 0 model metadata inspection without loading tensor payloads."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .errors import EngineError
from .model_spec import ModelReport, model_spec_from_config
from .runtime_limits import load_runtime_limits
from .safetensors import (
    DTYPE_BYTES,
    MAX_SHARDS,
    MAX_TENSORS,
    _get_files,
    _reject_duplicate_keys,
)

DEFAULT_MAX_MODEL_BYTES = 10 * 1024**3
_SHARED_LIMITS = load_runtime_limits()

class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


_SAFE_URL_OPEN = build_opener(_RejectRedirects()).open
REMOTE_TIMEOUT_SECONDS = int(_SHARED_LIMITS["maxOperationMs"]) / 1000


def _invalid(message: str, **details: Any) -> EngineError:
    return EngineError("MODEL_INVALID", message, details or None)


def _source_count_limit(value: int, maximum: int, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise EngineError("INVALID_REQUEST", f"{label} must be a positive integer.")
    if value > maximum:
        raise EngineError("INVALID_REQUEST", f"{label} cannot exceed the native parser cap of {maximum}.")
    return value


def _read_limited(path: Path, maximum: int, label: str) -> bytes:
    try:
        if path.is_symlink() or not path.is_file():
            raise _invalid(f"{label} is missing or is a symbolic link.", file=path.name)
        with path.open("rb") as handle:
            size_before = os.fstat(handle.fileno()).st_size
            if size_before > maximum:
                raise _invalid(f"{label} exceeds the {maximum}-byte limit.", file=path.name)
            raw = handle.read(maximum + 1)
            size_after = os.fstat(handle.fileno()).st_size
        if size_after > maximum or len(raw) != size_before or size_before != size_after:
            raise _invalid(f"{label} changed or exceeded the {maximum}-byte limit while being read.", file=path.name)
        return raw
    except EngineError:
        raise
    except OSError as exc:
        raise _invalid(f"Could not read {label}.", file=path.name, reason=str(exc)) from exc


def _json_object(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise _invalid(f"{label} must be valid UTF-8 JSON without duplicate keys.", reason=str(exc)) from exc
    if not isinstance(value, dict):
        raise _invalid(f"{label} must contain a JSON object.")
    return value


def _index_weight_map(index: dict[str, Any], max_tensors: int) -> dict[str, str]:
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise _invalid("model.safetensors.index.json must contain a non-empty weight_map.")
    if len(weight_map) > max_tensors:
        raise _invalid("Safetensors index exceeds the configured tensor limit.", tensorCount=len(weight_map), maxTensors=max_tensors)
    checked: dict[str, str] = {}
    for tensor_name, filename in weight_map.items():
        if (
            not isinstance(tensor_name, str)
            or not tensor_name
            or not isinstance(filename, str)
            or not filename
            or filename.startswith(("/", "\\"))
            or "\\" in filename
            or any(part in {"", ".", ".."} for part in filename.split("/"))
        ):
            raise _invalid("Safetensors index contains an invalid tensor name or shard path.")
        checked[tensor_name] = filename
    return checked


def _check_contiguous(tensors: list[dict[str, Any]], data_bytes: int, filename: str) -> None:
    intervals = sorted((item["start"], item["end"], item["name"]) for item in tensors)
    cursor = 0
    for start, end, name in intervals:
        if start != cursor:
            raise EngineError("TENSOR_INVALID", f"Safetensors payload is not contiguous before tensor {name}.")
        cursor = end
    if cursor != data_bytes:
        raise EngineError("TENSOR_INVALID", f"Safetensors payload in {filename} has {data_bytes - cursor} unindexed trailing bytes.")


def _report(
    configuration: dict[str, Any],
    config_bytes: bytes,
    tensor_rows: list[dict[str, Any]],
    file_digests: list[dict[str, str]],
    warnings: list[str],
) -> ModelReport:
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    spec = model_spec_from_config(configuration, config_hash)
    bytes_by_dtype: dict[str, int] = {}
    parameter_count = 0
    tensor_bytes = 0
    for tensor in tensor_rows:
        parameter_count += tensor["elementCount"]
        tensor_bytes += tensor["byteLength"]
        bytes_by_dtype[tensor["dtype"]] = bytes_by_dtype.get(tensor["dtype"], 0) + tensor["byteLength"]
    if parameter_count > 2**53 - 1 or tensor_bytes > 2**53 - 1 or any(value > 2**53 - 1 for value in bytes_by_dtype.values()):
        raise EngineError("MODEL_INVALID", "Model metadata totals exceed safe integer arithmetic.")
    if spec.family_id == "unknown":
        warnings.append(f"Model type {spec.model_type or '(missing)'} is not recognized; execution is not yet supported.")
    elif spec.family_id != "gpt2":
        warnings.append(f"Family {spec.family_id} is recognized from config metadata but has no completed execution verification in this report.")
    warnings.append("Safetensors file digests cover the 8-byte prefix and JSON header only; tensor payload bytes were not read or hashed.")
    return ModelReport(
        spec=spec,
        layer_count=spec.num_layers,
        attention_layout={"queryHeads": spec.num_attention_heads, "kvHeads": spec.num_kv_heads, "headDim": spec.head_dim},
        parameter_count=parameter_count,
        parameter_count_confidence="exact",
        tensor_count=len(tensor_rows),
        bytes_by_dtype=bytes_by_dtype,
        tensor_bytes=tensor_bytes,
        tensor_bytes_confidence="exact",
        files=file_digests,
        support_status="supported" if spec.family_id == "gpt2" else "not-yet-supported",
        warnings=warnings,
    )


def inspect_model_metadata(
    path: str | os.PathLike[str],
    *,
    max_model_bytes: int = DEFAULT_MAX_MODEL_BYTES,
    max_shards: int = MAX_SHARDS,
    max_tensors: int = MAX_TENSORS,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
    max_config_bytes: int | None = None,
) -> dict[str, Any]:
    """Inspect a local model directory, including only config/index/header bytes."""
    max_shards = _source_count_limit(max_shards, MAX_SHARDS, "max_shards")
    max_tensors = _source_count_limit(max_tensors, MAX_TENSORS, "max_tensors")
    max_header_bytes = _shared_limit(max_header_bytes, "maxHeaderBytes", "max_header_bytes")
    max_total_header_bytes = _shared_limit(max_total_header_bytes, "maxTotalHeaderBytes", "max_total_header_bytes")
    max_config_bytes = _shared_limit(max_config_bytes, "maxConfigJsonBytes", "max_config_bytes")
    limits = (max_model_bytes, max_shards, max_tensors, max_header_bytes, max_total_header_bytes, max_config_bytes)
    if any(type(value) is not int or value <= 0 for value in limits):
        raise EngineError("INVALID_REQUEST", "Metadata reader limits must be positive integers.")
    selected = Path(path).expanduser()
    if selected.is_file():
        if selected.suffix.lower() != ".safetensors":
            raise _invalid("Metadata inspection requires a model directory or Safetensors shard.")
        model_dir = selected.parent
    else:
        model_dir = selected
    if not model_dir.is_dir():
        raise _invalid("Metadata inspection requires a model directory with config.json.")
    config_bytes = _read_limited(model_dir / "config.json", max_config_bytes, "config.json")
    configuration = _json_object(config_bytes, "config.json")
    files, tensors = _get_files(
        model_dir,
        max_model_bytes,
        max_shards=max_shards,
        max_tensors=max_tensors,
        max_header_bytes=max_header_bytes,
        max_total_header_bytes=max_total_header_bytes,
        max_config_bytes=max_config_bytes,
    )
    if selected.is_file() and selected.resolve() not in files.shards:
        raise _invalid("Selected Safetensors shard is not part of the model directory index.", file=selected.name)

    rows: list[dict[str, Any]] = []
    digests = [{"name": "config.json", "scope": "config", "sha256": hashlib.sha256(config_bytes).hexdigest()}]
    index_path = files.root / "model.safetensors.index.json"
    if index_path.exists():
        index_bytes = _read_limited(index_path, max_config_bytes, "model.safetensors.index.json")
        digests.append({"name": "model.safetensors.index.json", "scope": "full", "sha256": hashlib.sha256(index_bytes).hexdigest()})

    for shard in files.shards:
        try:
            size = shard.stat().st_size
            with shard.open("rb") as handle:
                prefix = handle.read(8)
                if len(prefix) != 8:
                    raise _invalid("Safetensors file has a truncated 8-byte prefix.", file=shard.name)
                header_length = struct.unpack("<Q", prefix)[0]
                if header_length <= 0 or header_length > max_header_bytes or header_length > size - 8:
                    raise _invalid("Safetensors header length is invalid or exceeds the configured limit.", file=shard.name)
                header = handle.read(header_length)
            if len(header) != header_length:
                raise _invalid("Safetensors header changed while it was being read.", file=shard.name)
        except OSError as exc:
            raise _invalid("Could not hash Safetensors header.", file=shard.name, reason=str(exc)) from exc
        digest = hashlib.sha256(prefix + header).hexdigest()
        digests.append({"name": shard.relative_to(files.root).as_posix(), "scope": "header", "sha256": digest})
        data_start = 8 + header_length
        shard_rows: list[dict[str, Any]] = []
        for tensor in tensors.values():
            if tensor.location.file != shard:
                continue
            row = {
                "name": tensor.name,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
                "elementCount": tensor.element_count,
                "byteLength": tensor.byte_length,
                "start": tensor.location.start,
                "end": tensor.location.end,
            }
            shard_rows.append(row)
            rows.append(row)
        _check_contiguous(shard_rows, size - data_start, shard.name)

    if files.expected_weight_map is not None:
        expected = files.expected_weight_map
        if set(expected) != {row["name"] for row in rows}:
            raise EngineError("TENSOR_INVALID", "Safetensors index entries do not match parsed tensor headers.")
        for row in rows:
            actual = next((tensor.location.file.relative_to(files.root).as_posix() for tensor in tensors.values() if tensor.name == row["name"]), None)
            if expected[row["name"]] != actual:
                raise EngineError("TENSOR_INVALID", f"Safetensors index maps tensor {row['name']} to the wrong shard.")
    if not rows:
        raise _invalid("Safetensors headers describe no tensors.")
    clean_rows = [{key: value for key, value in row.items() if key not in {"start", "end"}} for row in rows]
    report = _report(configuration, config_bytes, clean_rows, digests, [])
    return report.to_dict()


def _remaining_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EngineError("OPERATION_TIMEOUT", "Remote metadata inspection exceeded the shared operation limit.")
    return min(REMOTE_TIMEOUT_SECONDS, remaining)


def _shared_limit(value: int | None, key: str, label: str) -> int:
    ceiling = int(_SHARED_LIMITS[key])
    if value is None:
        return ceiling
    if type(value) is not int or value <= 0:
        raise EngineError("INVALID_REQUEST", f"{label} must be a positive integer.")
    if value > ceiling:
        raise EngineError("INVALID_REQUEST", f"{label} cannot exceed the shared runtime limit v1 ceiling of {ceiling}.")
    return value


def _response_socket(response: Any) -> Any | None:
    pending = [response]
    visited: set[int] = set()
    for _ in range(6):
        next_pending: list[Any] = []
        for current in pending:
            if current is None or id(current) in visited:
                continue
            visited.add(id(current))
            if callable(getattr(current, "settimeout", None)):
                return current
            for attribute in ("fp", "raw", "_sock", "sock"):
                try:
                    child = getattr(current, attribute, None)
                except AttributeError:
                    child = None
                if child is not None and id(child) not in visited:
                    next_pending.append(child)
        pending = next_pending
        if not pending:
            break
    return None


def _read_response_limited(
    response: Any,
    maximum: int,
    label: str,
    deadline: float,
    *,
    exact_length: int | None = None,
) -> bytes:
    declared = response.headers.get("Content-Length")
    declared_bytes: int | None = None
    if declared is not None:
        try:
            declared_bytes = int(declared)
        except (TypeError, ValueError) as exc:
            raise _invalid(f"{label} response has an invalid Content-Length.") from exc
        if declared_bytes < 0:
            raise _invalid(f"{label} response has a negative Content-Length.")
        if declared_bytes > maximum:
            raise EngineError("MODEL_TOO_LARGE", f"{label} exceeds the {maximum}-byte metadata limit.")
        if exact_length is not None and declared_bytes != exact_length:
            raise _invalid(f"{label} Content-Length does not match the requested byte interval.")

    read_piece = getattr(response, "read1", None)
    if not callable(read_piece):
        read_piece = response.read
    chunks: list[bytes] = []
    total = 0
    while True:
        timeout = _remaining_timeout(deadline)
        connection = _response_socket(response)
        if connection is not None:
            try:
                connection.settimeout(timeout)
            except (OSError, ValueError) as exc:
                if time.monotonic() >= deadline:
                    raise EngineError("OPERATION_TIMEOUT", "Remote metadata inspection exceeded the shared operation limit.") from exc
                raise _invalid(f"Could not apply the remote read timeout for {label}.", reason=str(exc)) from exc
        requested = min(64 * 1024, maximum - total + 1)
        try:
            chunk = read_piece(requested)
        except TimeoutError as exc:
            raise EngineError("OPERATION_TIMEOUT", "Remote metadata inspection exceeded the shared operation limit.") from exc
        _remaining_timeout(deadline)
        if not chunk:
            break
        total += len(chunk)
        if total > maximum or (exact_length is not None and total > exact_length):
            raise EngineError("MODEL_TOO_LARGE", f"{label} exceeds its {exact_length if exact_length is not None else maximum}-byte response bound.")
        chunks.append(chunk)
    if declared_bytes is not None and total != declared_bytes:
        raise _invalid(f"{label} body length does not match Content-Length.")
    if exact_length is not None and total != exact_length:
        raise _invalid(f"{label} response returned a truncated byte interval.")
    return b"".join(chunks)


def _read_remote_file(
    url: str,
    maximum: int,
    label: str,
    opener: Callable[..., Any],
    deadline: float,
    *,
    allow_missing: bool = False,
) -> tuple[bytes | None, int | None]:
    request = Request(url, headers={"Accept-Encoding": "identity"})
    try:
        with opener(request, timeout=_remaining_timeout(deadline)) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            if status != 200:
                if allow_missing and status == 404:
                    return None, status
                raise _invalid(f"{label} request failed with HTTP {status}.")
            raw = _read_response_limited(response, maximum, label, deadline)
            return raw, status
    except HTTPError as exc:
        if allow_missing and exc.code == 404:
            return None, 404
        raise _invalid(f"{label} request failed with HTTP {exc.code}.") from exc
    except URLError as exc:
        raise _invalid(f"{label} request failed.", reason=str(exc.reason)) from exc


def _remote_range(url: str, start: int, end: int, opener: Callable[..., Any], deadline: float, expected_size: int | None = None) -> tuple[bytes, int]:
    request = Request(url, headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"})
    try:
        with opener(request, timeout=_remaining_timeout(deadline)) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()
            if status != 206:
                raise _invalid(f"Server did not honor HTTP Range for {url} (HTTP {status}).")
            value = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
            if match is None:
                raise _invalid("HTTP range response has an invalid Content-Range header.")
            actual_start, actual_end, size = map(int, match.groups())
            if actual_start != start or actual_end != end - 1 or size <= actual_end or (expected_size is not None and size != expected_size):
                raise _invalid("HTTP range response did not match the requested byte interval.")
            raw = _read_response_limited(response, end - start, "HTTP range response", deadline, exact_length=end - start)
            return raw, size
    except HTTPError as exc:
        raise _invalid(f"Safetensors HTTP range request failed with HTTP {exc.code}.") from exc
    except URLError as exc:
        raise _invalid("Safetensors HTTP range request failed.", reason=str(exc.reason)) from exc


class _RemoteSource:
    def __init__(self, url: str, name: str, opener: Callable[..., Any], deadline: float) -> None:
        self.url = url
        self.name = name
        self.opener = opener
        self.deadline = deadline
        prefix, self.size = _remote_range(url, 0, 8, opener, deadline)
        if self.size < 8:
            raise _invalid("Remote Safetensors file is shorter than its prefix.", file=name)
        self.cache: dict[tuple[int, int], bytes] = {(0, 8): prefix}

    def read(self, start: int, end: int) -> bytes:
        if start < 0 or end < start or end > self.size:
            raise _invalid("Remote Safetensors range is outside the file.", file=self.name)
        key = (start, end)
        if key not in self.cache:
            self.cache[key] = _remote_range(self.url, start, end, self.opener, self.deadline, self.size)[0]
        return self.cache[key]


def _parse_remote_source(source: _RemoteSource, max_header_bytes: int, max_tensors_remaining: int) -> tuple[list[dict[str, Any]], bytes]:
    prefix = source.read(0, 8)
    header_length = struct.unpack("<Q", prefix)[0]
    if header_length <= 0 or header_length > max_header_bytes or header_length > source.size - 8:
        raise _invalid("Remote Safetensors header length is invalid or exceeds the configured limit.", file=source.name)
    header_bytes = source.read(8, 8 + header_length)
    try:
        header = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise _invalid("Remote Safetensors header is invalid JSON or contains duplicate keys.", file=source.name, reason=str(exc)) from exc
    if not isinstance(header, dict):
        raise _invalid("Remote Safetensors header must be a JSON object.", file=source.name)
    data_size = source.size - 8 - header_length
    rows: list[dict[str, Any]] = []
    for name, item in header.items():
        if name == "__metadata__":
            continue
        if len(rows) >= max_tensors_remaining:
            raise EngineError("MODEL_TOO_LARGE", "Remote model exceeds the configured tensor limit.")
        if not isinstance(name, str) or not name or not isinstance(item, dict):
            raise _invalid("Remote Safetensors tensor descriptor is malformed.", file=source.name)
        dtype = item.get("dtype")
        shape = item.get("shape")
        offsets = item.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES or not isinstance(shape, list) or not shape or any(type(size) is not int or size <= 0 for size in shape):
            raise EngineError("TENSOR_INVALID", f"Remote tensor {name} has an unsupported dtype or shape.")
        elements = 1
        for dimension in shape:
            if elements > (2**63 - 1) // dimension:
                raise EngineError("TENSOR_INVALID", f"Remote tensor {name} shape overflows supported bounds.")
            elements *= dimension
        byte_length = elements * DTYPE_BYTES[dtype]
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(value) is not int for value in offsets):
            raise EngineError("TENSOR_INVALID", f"Remote tensor {name} has invalid offsets.")
        start, end = offsets
        if start < 0 or end < start or end > data_size or end - start != byte_length:
            raise EngineError("TENSOR_INVALID", f"Remote tensor {name} offsets do not match its shape and dtype.")
        rows.append({"name": name, "shape": shape, "dtype": dtype, "elementCount": elements, "byteLength": byte_length, "start": start, "end": end, "fileName": source.name})
    _check_contiguous(rows, data_size, source.name)
    return rows, prefix + header_bytes


def _inspect_remote_model_metadata(
    config_url: str,
    *,
    base_url: str | None = None,
    opener: Callable[..., Any],
    max_shards: int = MAX_SHARDS,
    max_tensors: int = MAX_TENSORS,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
    max_config_bytes: int | None = None,
    max_operation_ms: int | None = None,
) -> dict[str, Any]:
    """Inspect an explicitly named remote model using config/index GETs and weight-header Range requests."""
    max_shards = _source_count_limit(max_shards, MAX_SHARDS, "max_shards")
    max_tensors = _source_count_limit(max_tensors, MAX_TENSORS, "max_tensors")
    max_header_bytes = _shared_limit(max_header_bytes, "maxHeaderBytes", "max_header_bytes")
    max_total_header_bytes = _shared_limit(max_total_header_bytes, "maxTotalHeaderBytes", "max_total_header_bytes")
    max_config_bytes = _shared_limit(max_config_bytes, "maxConfigJsonBytes", "max_config_bytes")
    max_operation_ms = _shared_limit(max_operation_ms, "maxOperationMs", "max_operation_ms")
    limits = (max_shards, max_tensors, max_header_bytes, max_total_header_bytes, max_config_bytes, max_operation_ms)
    if any(type(value) is not int or value <= 0 for value in limits):
        raise EngineError("INVALID_REQUEST", "Metadata reader limits must be positive integers.")
    config_parsed = urlparse(config_url)
    if config_parsed.scheme not in {"http", "https"} or not config_parsed.netloc or config_parsed.username or config_parsed.password:
        raise _invalid("config_url must be an absolute HTTP or HTTPS URL.")
    deadline = time.monotonic() + max_operation_ms / 1000
    config_bytes, _ = _read_remote_file(config_url, max_config_bytes, "config.json", opener, deadline)
    assert config_bytes is not None
    configuration = _json_object(config_bytes, "config.json")
    base = base_url or urljoin(config_url, ".")
    base_parsed = urlparse(base)
    if base_parsed.scheme != config_parsed.scheme or base_parsed.netloc != config_parsed.netloc:
        raise _invalid("Remote config and model files must use the same origin.")
    base = base if base.endswith("/") else base + "/"
    index_bytes, index_status = _read_remote_file(urljoin(base, "model.safetensors.index.json"), max_config_bytes, "model.safetensors.index.json", opener, deadline, allow_missing=True)
    if index_status == 404:
        names = ["model.safetensors"]
        weight_map = None
    else:
        assert index_bytes is not None
        weight_map = _index_weight_map(_json_object(index_bytes, "model.safetensors.index.json"), max_tensors)
        names = sorted(set(weight_map.values()))
    if len(names) > max_shards:
        raise EngineError("MODEL_TOO_LARGE", f"Remote model exceeds the configured {max_shards}-shard limit.")
    sources: list[_RemoteSource] = []
    header_total = 0
    for name in names:
        if name.startswith("/") or "\\" in name or any(part in {"", ".", ".."} for part in name.split("/")):
            raise _invalid("Remote Safetensors index contains an unsafe shard path.")
        url = urljoin(base, "/".join(quote(part) for part in name.split("/")))
        source = _RemoteSource(url, name, opener, deadline)
        prefix = source.read(0, 8)
        header_length = struct.unpack("<Q", prefix)[0]
        if header_length <= 0 or header_length > max_header_bytes or header_length > source.size - 8:
            raise _invalid("Remote Safetensors header length is invalid or exceeds the configured limit.", file=name)
        header_total += header_length
        if header_total > max_total_header_bytes:
            raise _invalid("Combined remote Safetensors headers exceed the configured limit.", headerBytes=header_total, maxHeaderBytes=max_total_header_bytes)
        sources.append(source)
    rows: list[dict[str, Any]] = []
    digests = [
        {"name": "config.json", "scope": "config", "sha256": hashlib.sha256(config_bytes).hexdigest()},
    ]
    if index_bytes is not None:
        digests.append({"name": "model.safetensors.index.json", "scope": "full", "sha256": hashlib.sha256(index_bytes).hexdigest()})
    for source in sources:
        shard_rows, header_bytes = _parse_remote_source(source, max_header_bytes, max_tensors - len(rows))
        rows.extend(shard_rows)
        digests.append({"name": source.name, "scope": "header", "sha256": hashlib.sha256(header_bytes).hexdigest()})
    if not rows:
        raise _invalid("Remote Safetensors headers describe no tensors.")
    if weight_map is not None:
        if set(weight_map) != {row["name"] for row in rows}:
            raise EngineError("TENSOR_INVALID", "Remote Safetensors index entries do not match parsed headers.")
        for row in rows:
            if weight_map[row["name"]] != row["fileName"]:
                raise EngineError("TENSOR_INVALID", f"Remote Safetensors index maps tensor {row['name']} to the wrong shard.")
    _remaining_timeout(deadline)
    clean_rows = [{key: value for key, value in row.items() if key not in {"start", "end", "fileName"}} for row in rows]
    _remaining_timeout(deadline)
    report = _report(configuration, config_bytes, clean_rows, digests, []).to_dict()
    _remaining_timeout(deadline)
    return report


def _run_remote_reader_process(
    config_url: str,
    *,
    base_url: str | None,
    max_shards: int,
    max_tensors: int,
    max_header_bytes: int | None,
    max_total_header_bytes: int | None,
    max_config_bytes: int | None,
    max_operation_ms: int,
) -> dict[str, Any]:
    deadline = time.monotonic() + max_operation_ms / 1000
    request_payload = json.dumps({
        "configUrl": config_url,
        "baseUrl": base_url,
        "maxShards": max_shards,
        "maxTensors": max_tensors,
        "maxHeaderBytes": max_header_bytes,
        "maxTotalHeaderBytes": max_total_header_bytes,
        "maxConfigBytes": max_config_bytes,
        "maxOperationMs": max_operation_ms,
    }, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "alter_engine.metadata_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise EngineError("OPERATION_UNSUPPORTED", "Could not start the bounded remote metadata reader process.", {"reason": str(exc)}) from exc

    try:
        timeout = _remaining_timeout(deadline)
        try:
            output, _ = process.communicate(input=request_payload, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise EngineError("OPERATION_TIMEOUT", "Remote metadata inspection exceeded the shared operation limit.") from exc
        _remaining_timeout(deadline)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.communicate()
        raise

    if process.returncode != 0:
        raise _invalid("Bounded remote metadata reader process exited without a report.", exitCode=process.returncode)
    try:
        response = json.loads(output.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _invalid("Bounded remote metadata reader returned invalid JSON.") from exc
    _remaining_timeout(deadline)
    if not isinstance(response, dict) or type(response.get("ok")) is not bool:
        raise _invalid("Bounded remote metadata reader returned an invalid response envelope.")
    if response["ok"] is False:
        error = response.get("error")
        if not isinstance(error, dict) or not isinstance(error.get("code"), str) or not isinstance(error.get("message"), str):
            raise _invalid("Bounded remote metadata reader returned a malformed error.")
        details = error.get("details")
        raise EngineError(error["code"], error["message"], details if isinstance(details, dict) else None)
    report = response.get("report")
    if not isinstance(report, dict):
        raise _invalid("Bounded remote metadata reader did not return a report.")
    _remaining_timeout(deadline)
    return report


def inspect_remote_model_metadata(
    config_url: str,
    *,
    base_url: str | None = None,
    opener: Callable[..., Any] | None = None,
    max_shards: int = MAX_SHARDS,
    max_tensors: int = MAX_TENSORS,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
    max_config_bytes: int | None = None,
    max_operation_ms: int | None = None,
) -> dict[str, Any]:
    """Inspect an explicit remote model under a killable default-path deadline.

    Passing an opener is a deterministic test/integration seam and executes in
    the current process; its deadline is cooperative. The default opener runs
    in a child process that can be terminated even during DNS, connect, or
    response-header acquisition.
    """
    if opener is not None:
        return _inspect_remote_model_metadata(
            config_url,
            base_url=base_url,
            opener=opener,
            max_shards=max_shards,
            max_tensors=max_tensors,
            max_header_bytes=max_header_bytes,
            max_total_header_bytes=max_total_header_bytes,
            max_config_bytes=max_config_bytes,
            max_operation_ms=max_operation_ms,
        )

    max_shards = _source_count_limit(max_shards, MAX_SHARDS, "max_shards")
    max_tensors = _source_count_limit(max_tensors, MAX_TENSORS, "max_tensors")
    bounded_header_bytes = _shared_limit(max_header_bytes, "maxHeaderBytes", "max_header_bytes")
    bounded_total_header_bytes = _shared_limit(max_total_header_bytes, "maxTotalHeaderBytes", "max_total_header_bytes")
    bounded_config_bytes = _shared_limit(max_config_bytes, "maxConfigJsonBytes", "max_config_bytes")
    bounded_operation_ms = _shared_limit(max_operation_ms, "maxOperationMs", "max_operation_ms")
    return _run_remote_reader_process(
        config_url,
        base_url=base_url,
        max_shards=max_shards,
        max_tensors=max_tensors,
        max_header_bytes=bounded_header_bytes,
        max_total_header_bytes=bounded_total_header_bytes,
        max_config_bytes=bounded_config_bytes,
        max_operation_ms=bounded_operation_ms,
    )
