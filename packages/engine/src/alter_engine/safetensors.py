from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adapters import supported_operations
from .errors import EngineError
from .runtime_limits import model_metadata_limits

_fstat = os.fstat

MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_TOTAL_HEADER_BYTES = 32 * 1024 * 1024
_NATIVE_METADATA_LIMITS = model_metadata_limits("native")
MAX_SHARDS = _NATIVE_METADATA_LIMITS["maxShards"]
MAX_TENSORS = _NATIVE_METADATA_LIMITS["maxTensors"]
MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_DIMENSION = (1 << 63) - 1

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
VALUE_FORMAT = {
    "BOOL": "<?",
    "U8": "<B",
    "I8": "<b",
    "I16": "<h",
    "U16": "<H",
    "F16": "<e",
    "I32": "<i",
    "U32": "<I",
    "F32": "<f",
    "I64": "<q",
    "U64": "<Q",
    "F64": "<d",
}


@dataclass(frozen=True)
class TensorLocation:
    file: Path
    data_start: int
    start: int
    end: int


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    element_count: int
    byte_length: int
    location: TensorLocation

    def descriptor(self) -> dict[str, Any]:
        layer, component = infer_component(self.name)
        result: dict[str, Any] = {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "elementCount": self.element_count,
            "byteLength": self.byte_length,
        }
        if layer is not None:
            result["layer"] = layer
        if component is not None:
            result["component"] = component
        return result


@dataclass(frozen=True)
class ModelFiles:
    root: Path
    shards: tuple[Path, ...]
    total_file_bytes: int
    config: dict[str, Any]
    model_id: str | None
    expected_weight_map: dict[str, str] | None = None


def _error(code: str, message: str, **details: Any) -> EngineError:
    return EngineError(code, message, details or None)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _safe_hf_repo_id(value: Any) -> str | None:
    """Return a syntactically safe Hub repo ID, never a filesystem path."""
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 193:
        return None
    if value.startswith(("/", "\\", "~")) or "\\" in value or re.match(r"^[A-Za-z]:", value):
        return None
    parts = value.split("/")
    if len(parts) > 2 or any(part in {"", ".", ".."} for part in parts):
        return None
    for part in parts:
        if (
            len(part) > 96
            or not re.fullmatch(r"[A-Za-z0-9._-]+", part)
            or part.startswith((".", "-"))
            or part.endswith((".", "-"))
            or ".." in part
            or "--" in part
        ):
            return None
    return value


def _read_json(path: Path, max_bytes: int, label: str) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            size_before = _fstat(handle.fileno()).st_size
            if size_before > max_bytes:
                raise _error("MODEL_INVALID", f"{label} exceeds the {max_bytes} byte parsing limit.")
            raw = handle.read(max_bytes)
            size_after = _fstat(handle.fileno()).st_size
        if size_after > max_bytes:
            raise _error("MODEL_INVALID", f"{label} exceeds the {max_bytes} byte parsing limit.")
        if size_before != size_after or len(raw) != size_before:
            raise _error("MODEL_INVALID", f"{label} changed while it was being read.")
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except EngineError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise _error("MODEL_INVALID", f"Could not read valid {label}.", reason=str(exc)) from exc
    if not isinstance(parsed, dict):
        raise _error("MODEL_INVALID", f"{label} must contain a JSON object.")
    return parsed


def _safe_model_files(
    path: str | os.PathLike[str],
    max_model_bytes: int,
    *,
    max_shards: int | None = None,
    max_tensors: int | None = None,
    max_config_bytes: int | None = None,
) -> ModelFiles:
    max_shards = MAX_SHARDS if max_shards is None else max_shards
    max_tensors = MAX_TENSORS if max_tensors is None else max_tensors
    max_config_bytes = MAX_CONFIG_BYTES if max_config_bytes is None else max_config_bytes
    if any(type(value) is not int or value <= 0 for value in (max_shards, max_tensors, max_config_bytes)):
        raise _error("INVALID_REQUEST", "Metadata shard, tensor, and config limits must be positive integers.")
    selected = Path(path).expanduser()
    if not selected.exists():
        raise _error("MODEL_INVALID", "The model path does not exist.")
    if selected.is_file():
        if selected.suffix.lower() != ".safetensors":
            raise _error("MODEL_FORMAT_UNSUPPORTED", "Native inspection currently accepts Safetensors files or Hugging Face model directories.")
        files = (selected.resolve(),)
        root = selected.parent.resolve()
    elif selected.is_dir():
        root = selected.resolve()
        config_path = root / "config.json"
        if config_path.is_symlink() or not config_path.is_file():
            raise _error("MODEL_INVALID", "A model directory must include config.json.")
        index_path = root / "model.safetensors.index.json"
        expected_weight_map: dict[str, str] | None = None
        if index_path.is_file():
            if index_path.is_symlink():
                raise _error("MODEL_INVALID", "Safetensors index must not be a symbolic link.")
            index = _read_json(index_path, max_config_bytes, "Safetensors index")
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise _error("MODEL_INVALID", "The Safetensors index has no valid weight_map.")
            if len(weight_map) > max_tensors:
                raise _error("MODEL_INVALID", f"The Safetensors index exceeds the {max_tensors} tensor limit.", tensorCount=len(weight_map), maxTensors=max_tensors)
            expected_weight_map = {}
            names = set()
            for tensor_name, filename in weight_map.items():
                if not isinstance(tensor_name, str) or not tensor_name or not isinstance(filename, str) or not filename or Path(filename).is_absolute():
                    raise _error("MODEL_INVALID", "The Safetensors index contains an invalid shard path.")
                candidate = (root / filename).resolve()
                try:
                    candidate.relative_to(root)
                except ValueError as exc:
                    raise _error("MODEL_INVALID", "A Safetensors shard path escapes the model directory.") from exc
                names.add(candidate)
                expected_weight_map[tensor_name] = filename.replace("\\", "/")
            if len(names) > max_shards:
                raise _error("MODEL_INVALID", f"The model exceeds the {max_shards} shard limit.", shardCount=len(names), maxShards=max_shards)
            files = tuple(sorted(names, key=lambda item: str(item).casefold()))
        else:
            singles = sorted(root.glob("*.safetensors"), key=lambda item: item.name.casefold())
            if len(singles) != 1:
                raise _error("MODEL_INVALID", "Expected one model.safetensors file or a valid model.safetensors.index.json.")
            files = tuple(singles)
    else:
        raise _error("MODEL_INVALID", "The model path must be a regular file or directory.")

    if len(files) > max_shards:
        raise _error("MODEL_INVALID", f"The model exceeds the {max_shards} shard limit.", shardCount=len(files), maxShards=max_shards)

    total = 0
    for shard in files:
        if not shard.is_file():
            raise _error("MODEL_INVALID", "A model shard is missing.", file=shard.name)
        try:
            if selected.is_dir():
                shard.resolve().relative_to(root)
        except ValueError as exc:
            raise _error("MODEL_INVALID", "A model shard resolves outside the model directory.") from exc
        total += shard.stat().st_size
    config: dict[str, Any] = {}
    if selected.is_dir():
        config = _read_json(root / "config.json", max_config_bytes, "model config.json")
        counted = {path.resolve() for path in files}
        related_names = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json")
        for related_name in related_names:
            related = root / related_name
            if related.is_file() and related.resolve() not in counted:
                if related.is_symlink():
                    raise _error("MODEL_INVALID", "Model metadata files must not be symbolic links.", file=related_name)
                total += related.stat().st_size
                counted.add(related.resolve())
    if total > max_model_bytes:
        raise _error("MODEL_TOO_LARGE", "Model files exceed the configured byte limit.", actualBytes=total, maxModelBytes=max_model_bytes)
    model_id = _safe_hf_repo_id(config.get("_name_or_path"))
    return ModelFiles(root, files, total, config, model_id, expected_weight_map if selected.is_dir() else None)


def checkpoint_content_identity(
    path: str | os.PathLike[str],
    *,
    max_model_bytes: int = 10 * 1024**3,
) -> dict[str, Any]:
    """Stream-hash the local weights and inference metadata used by the engine."""
    model_files = _safe_model_files(path, max_model_bytes)
    paths = set(model_files.shards)
    if Path(path).expanduser().is_dir():
        for name in (
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
        ):
            candidate = model_files.root / name
            if candidate.is_file():
                paths.add(candidate.resolve())

    file_rows: list[dict[str, Any]] = []
    for file_path in sorted(paths, key=lambda item: item.relative_to(model_files.root).as_posix()):
        if file_path.is_symlink() or not file_path.is_file():
            raise _error("MODEL_INVALID", "Checkpoint content files must be regular, non-symbolic-link files.", file=file_path.name)
        try:
            before = file_path.stat()
            digest = hashlib.sha256()
            with file_path.open("rb") as handle:
                opened = os.fstat(handle.fileno())
                if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
                    raise _error("MODEL_INVALID", "Checkpoint file changed while its content identity was being prepared.", file=file_path.name)
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
                after = os.fstat(handle.fileno())
            if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
                raise _error("MODEL_INVALID", "Checkpoint file changed while its content identity was being prepared.", file=file_path.name)
        except EngineError:
            raise
        except OSError as exc:
            raise _error("MODEL_INVALID", "Could not hash local checkpoint content.", file=file_path.name, reason=str(exc)) from exc
        file_rows.append({
            "file": file_path.relative_to(model_files.root).as_posix(),
            "sizeBytes": before.st_size,
            "sha256": digest.hexdigest(),
        })

    aggregate = hashlib.sha256(json.dumps(file_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"algorithm": "sha256", "files": file_rows, "sha256": aggregate}


def infer_component(name: str) -> tuple[int | None, str | None]:
    match = re.search(r"(?:^|\.)h\.(\d+)\.", name)
    if match is None:
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    layer = int(match.group(1)) if match else None
    lower = name.lower()
    component = "attn" if ".attn." in lower or ".attention." in lower else "mlp" if ".mlp." in lower or ".feed_forward." in lower else None
    return layer, component


def _preflight_shard_headers(
    shards: tuple[Path, ...],
    *,
    max_shards: int | None = None,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
) -> tuple[tuple[Path, int, int], ...]:
    max_shards = MAX_SHARDS if max_shards is None else max_shards
    max_header_bytes = MAX_HEADER_BYTES if max_header_bytes is None else max_header_bytes
    max_total_header_bytes = MAX_TOTAL_HEADER_BYTES if max_total_header_bytes is None else max_total_header_bytes
    if len(shards) > max_shards:
        raise _error("MODEL_INVALID", f"The model exceeds the {max_shards} shard limit.", shardCount=len(shards), maxShards=max_shards)
    plans = []
    total_header_bytes = 0
    for path in shards:
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                prefix = handle.read(8)
        except OSError as exc:
            raise _error("MODEL_INVALID", "Could not read a Safetensors shard header prefix.", file=path.name) from exc
        if len(prefix) != 8:
            raise _error("MODEL_INVALID", "Safetensors file is shorter than its header prefix.", file=path.name)
        header_length = struct.unpack("<Q", prefix)[0]
        if header_length > max_header_bytes or header_length > size - 8:
            raise _error("MODEL_INVALID", "Safetensors header length is invalid or exceeds the parsing limit.", file=path.name, headerBytes=header_length)
        if header_length > max_total_header_bytes:
            raise _error("MODEL_INVALID", "A Safetensors header exceeds the combined parsing limit.", file=path.name, headerBytes=header_length, maxHeaderBytes=max_total_header_bytes)
        total_header_bytes += header_length
        if total_header_bytes > max_total_header_bytes:
            raise _error(
                "MODEL_INVALID",
                f"Combined Safetensors headers exceed the {max_total_header_bytes} byte parsing limit.",
                headerBytes=total_header_bytes,
                maxHeaderBytes=max_total_header_bytes,
            )
        plans.append((path, size, header_length))
    return tuple(plans)


def _parse_shard(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_header_length: int | None = None,
    tensor_count_offset: int = 0,
    max_tensors: int | None = None,
    max_header_bytes: int | None = None,
) -> tuple[dict[str, TensorInfo], int]:
    max_tensors = MAX_TENSORS if max_tensors is None else max_tensors
    max_header_bytes = MAX_HEADER_BYTES if max_header_bytes is None else max_header_bytes
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise _error("MODEL_INVALID", "Safetensors file is shorter than its header prefix.", file=path.name)
            header_length = struct.unpack("<Q", prefix)[0]
            if header_length > max_header_bytes or header_length > size - 8:
                raise _error("MODEL_INVALID", "Safetensors header length is invalid or exceeds the parsing limit.", file=path.name, headerBytes=header_length)
            if (
                expected_size is not None and size != expected_size
                or expected_header_length is not None and header_length != expected_header_length
            ):
                raise _error("MODEL_INVALID", "Safetensors shard changed after header preflight.", file=path.name)
            header_bytes = handle.read(header_length)
        header = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except EngineError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, struct.error) as exc:
        raise _error("MODEL_INVALID", "Could not parse the Safetensors header.", file=path.name, reason=str(exc)) from exc
    if not isinstance(header, dict):
        raise _error("MODEL_INVALID", "Safetensors header must be a JSON object.", file=path.name)

    data_start = 8 + header_length
    data_length = size - data_start
    tensors: dict[str, TensorInfo] = {}
    ranges: list[tuple[int, int, str]] = []
    tensor_count = 0
    for name, value in header.items():
        if name == "__metadata__":
            if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                raise _error("MODEL_INVALID", "Safetensors metadata must be a string-to-string object.", file=path.name)
            continue
        tensor_count += 1
        if tensor_count > max_tensors:
            raise _error("MODEL_INVALID", f"Safetensors shard exceeds the {max_tensors} tensor limit.", file=path.name, tensorCount=tensor_count, maxTensors=max_tensors)
        if tensor_count_offset + tensor_count > max_tensors:
            raise _error("MODEL_INVALID", f"The model exceeds the {max_tensors} tensor limit.", tensorCount=tensor_count_offset + tensor_count, maxTensors=max_tensors)
        if not isinstance(name, str) or not name or not isinstance(value, dict):
            raise _error("MODEL_INVALID", "Safetensors tensor entry is malformed.", file=path.name)
        dtype = value.get("dtype")
        shape = value.get("shape")
        offsets = value.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise _error("TENSOR_INVALID", "Safetensors tensor uses an unsupported dtype.", tensor=name, dtype=dtype)
        if not isinstance(shape, list) or any(type(dimension) is not int or dimension <= 0 for dimension in shape):
            raise _error("TENSOR_INVALID", "Tensor shape must contain positive integers.", tensor=name)
        element_count = 1
        for dimension in shape:
            if dimension and element_count > MAX_DIMENSION // dimension:
                raise _error("TENSOR_INVALID", "Tensor shape element count overflows supported bounds.", tensor=name)
            element_count *= dimension
        byte_length = element_count * DTYPE_BYTES[dtype]
        if byte_length > MAX_DIMENSION:
            raise _error("TENSOR_INVALID", "Tensor byte length overflows supported bounds.", tensor=name)
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(item) is not int for item in offsets):
            raise _error("TENSOR_INVALID", "Tensor data_offsets must be a pair of integers.", tensor=name)
        start, end = offsets
        if start < 0 or end < start or end > data_length or end - start != byte_length:
            raise _error("TENSOR_INVALID", "Tensor data range does not match its declared shape and dtype.", tensor=name)
        ranges.append((start, end, name))
        tensors[name] = TensorInfo(name, tuple(shape), dtype, element_count, byte_length, TensorLocation(path, data_start, start, end))

    ranges.sort()
    for previous, current in itertools.pairwise(ranges):
        if current[0] < previous[1]:
            raise _error("TENSOR_INVALID", "Safetensors data ranges overlap.", firstTensor=previous[2], secondTensor=current[2])
    return tensors, size


def _load_tensors(
    files: ModelFiles,
    *,
    max_shards: int | None = None,
    max_tensors: int | None = None,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
) -> dict[str, TensorInfo]:
    max_shards = MAX_SHARDS if max_shards is None else max_shards
    max_tensors = MAX_TENSORS if max_tensors is None else max_tensors
    max_header_bytes = MAX_HEADER_BYTES if max_header_bytes is None else max_header_bytes
    max_total_header_bytes = MAX_TOTAL_HEADER_BYTES if max_total_header_bytes is None else max_total_header_bytes
    result: dict[str, TensorInfo] = {}
    for shard, expected_size, expected_header_length in _preflight_shard_headers(
        files.shards,
        max_shards=max_shards,
        max_header_bytes=max_header_bytes,
        max_total_header_bytes=max_total_header_bytes,
    ):
        tensors, _ = _parse_shard(
            shard,
            expected_size=expected_size,
            expected_header_length=expected_header_length,
            tensor_count_offset=len(result),
            max_tensors=max_tensors,
            max_header_bytes=max_header_bytes,
        )
        duplicates = result.keys() & tensors.keys()
        if duplicates:
            raise _error("TENSOR_INVALID", "Tensor names are duplicated across model shards.", tensor=min(duplicates))
        result.update(tensors)
    if files.expected_weight_map is not None:
        if result.keys() != files.expected_weight_map.keys():
            missing = sorted(files.expected_weight_map.keys() - result.keys())
            extra = sorted(result.keys() - files.expected_weight_map.keys())
            raise _error("TENSOR_INVALID", "Safetensors index entries do not match tensors found in shards.", missing=missing[:5], extra=extra[:5])
        for name, tensor in result.items():
            shard_name = tensor.location.file.relative_to(files.root).as_posix()
            if files.expected_weight_map[name] != shard_name:
                raise _error("TENSOR_INVALID", "Safetensors index points a tensor to the wrong shard.", tensor=name)
    return result


def _get_files(
    path: str | os.PathLike[str],
    max_model_bytes: int,
    *,
    max_shards: int | None = None,
    max_tensors: int | None = None,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
    max_config_bytes: int | None = None,
) -> tuple[ModelFiles, dict[str, TensorInfo]]:
    max_shards = MAX_SHARDS if max_shards is None else max_shards
    max_tensors = MAX_TENSORS if max_tensors is None else max_tensors
    max_header_bytes = MAX_HEADER_BYTES if max_header_bytes is None else max_header_bytes
    max_total_header_bytes = MAX_TOTAL_HEADER_BYTES if max_total_header_bytes is None else max_total_header_bytes
    max_config_bytes = MAX_CONFIG_BYTES if max_config_bytes is None else max_config_bytes
    files = _safe_model_files(path, max_model_bytes, max_shards=max_shards, max_tensors=max_tensors, max_config_bytes=max_config_bytes)
    return files, _load_tensors(
        files,
        max_shards=max_shards,
        max_tensors=max_tensors,
        max_header_bytes=max_header_bytes,
        max_total_header_bytes=max_total_header_bytes,
    )


def _architecture(files: ModelFiles, tensors: dict[str, TensorInfo]) -> str:
    model_type = files.config.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    if any(name.startswith("transformer.h.") for name in tensors):
        return "gpt2 (inferred from tensor names)"
    return "unknown"


def inspect_model(
    path: str | os.PathLike[str],
    *,
    max_model_bytes: int = 10 * 1024**3,
    max_header_bytes: int | None = None,
    max_total_header_bytes: int | None = None,
    max_config_bytes: int | None = None,
) -> dict[str, Any]:
    if max_model_bytes <= 0:
        raise _error("INVALID_REQUEST", "max_model_bytes must be positive.")
    files, tensors = _get_files(
        path,
        max_model_bytes,
        max_header_bytes=max_header_bytes,
        max_total_header_bytes=max_total_header_bytes,
        max_config_bytes=max_config_bytes,
    )
    model_type = files.config.get("model_type")
    supported = supported_operations(model_type)
    layer_count = files.config.get("n_layer", files.config.get("num_hidden_layers"))
    head_count = files.config.get("n_head", files.config.get("num_attention_heads"))
    hidden = files.config.get("n_embd", files.config.get("hidden_size"))
    mlp = files.config.get("n_inner")
    if type(mlp) is not int or mlp <= 0:
        mlp = files.config.get("intermediate_size")
    if (type(mlp) is not int or mlp <= 0) and model_type == "gpt2" and type(hidden) is int and hidden > 0:
        # GPT-2 uses a four-times hidden-width MLP when n_inner is null.
        mlp = 4 * hidden
    vocab = files.config.get("vocab_size")
    context = files.config.get("n_positions", files.config.get("max_position_embeddings"))
    # File size includes the listed weight shards and related model/tokenizer files.
    total_bytes = files.total_file_bytes
    fingerprint_config = dict(files.config)
    if files.model_id is None:
        # `_name_or_path` is source-local metadata when it is not a safe Hub ID.
        # Excluding it keeps the content/layout fingerprint stable across moves.
        fingerprint_config.pop("_name_or_path", None)
    fingerprint_payload = {
        "config": fingerprint_config,
        "shards": [
            {
                "name": shard.relative_to(files.root).as_posix() if files.root.is_dir() else shard.name,
                "bytes": shard.stat().st_size,
            }
            for shard in files.shards
        ],
        "tensors": [
            {"name": tensor.name, "shape": tensor.shape, "dtype": tensor.dtype, "byteLength": tensor.byte_length}
            for tensor in tensors.values()
        ],
    }
    fingerprint_digest = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    fingerprint = "manifest-sha256:" + fingerprint_digest
    architecture = _architecture(files, tensors)
    architecture_label = files.config.get("model_type")
    if not isinstance(architecture_label, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", architecture_label):
        architecture_label = "model"
    model_id = files.model_id or f"local-{architecture_label.lower()}-{fingerprint_digest[:16]}"
    display_name = files.model_id or f"Local {architecture_label} model"
    return {
        "schemaVersion": "1.0",
        "modelId": model_id,
        "checkpointContent": checkpoint_content_identity(path, max_model_bytes=max_model_bytes),
        "displayName": display_name,
        "architecture": architecture,
        "format": "safetensors",
        "parameterCount": sum(t.element_count for t in tensors.values()),
        "tensorCount": len(tensors),
        "totalFileBytes": total_bytes,
        "supportedOperations": supported,
        "fingerprint": fingerprint,
        "tensors": [tensor.descriptor() for tensor in tensors.values()],
        "limitations": [
            "Static inspection validates Safetensors metadata and computes tensor statistics without loading model weights into a framework.",
            "Native execution is limited to explicitly registered local causal language model families and operations reported in supportedOperations.",
            "The manifest-sha256 fingerprint identifies model metadata and tensor layout, not weight bytes; checkpointContent separately records streamed hashes for weights and inference metadata.",
        ],
        "architectureDetails": (
            {"modelType": model_type} if isinstance(model_type, str) and model_type else {}
        ) | {
            key: value for key, value in {
                "layers": layer_count,
                "attentionHeads": head_count,
                "hiddenSize": hidden,
                "mlpSize": mlp,
                "vocabularySize": vocab,
                "contextLength": context,
            }.items()
            if type(value) is int and value > 0
        },
        "estimatedExecutionBytes": total_bytes * 3,
    }


def list_tensors(
    path: str | os.PathLike[str],
    *,
    name: str | None = None,
    layer: int | None = None,
    component: str | None = None,
    dtype: str | None = None,
    limit: int = 200,
    max_model_bytes: int = 10 * 1024**3,
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 10000:
        raise _error("INVALID_REQUEST", "Tensor output limit must be between 1 and 10000.")
    _, tensors = _get_files(path, max_model_bytes)
    result = []
    for tensor in tensors.values():
        descriptor = tensor.descriptor()
        if name and name.casefold() not in tensor.name.casefold():
            continue
        if layer is not None and descriptor.get("layer") != layer:
            continue
        if component and descriptor.get("component") != component:
            continue
        if dtype and tensor.dtype.casefold() != dtype.casefold():
            continue
        result.append(descriptor)
        if len(result) >= limit:
            break
    return result


def _decode_values(raw: bytes, dtype: str) -> Iterable[float]:
    if dtype == "BF16":
        for (bits,) in struct.iter_unpack("<H", raw):
            yield struct.unpack("<f", struct.pack("<I", bits << 16))[0]
        return
    value_format = VALUE_FORMAT.get(dtype)
    if value_format is None:
        raise _error("OPERATION_UNSUPPORTED", "Statistics do not support this tensor dtype.", dtype=dtype)
    for (value,) in struct.iter_unpack(value_format, raw):
        yield float(value)


def tensor_stats(
    path: str | os.PathLike[str],
    tensor_name: str,
    *,
    max_elements: int = 1_000_000,
    seed: int = 0,
    max_model_bytes: int = 10 * 1024**3,
    chunk_bytes: int = 4 * 1024**2,
) -> dict[str, Any]:
    if max_elements < 1 or chunk_bytes < 1024:
        raise _error("INVALID_REQUEST", "max_elements and chunk_bytes must be positive bounded values.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > (1 << 53) - 1:
        raise _error("INVALID_REQUEST", "seed must be a non-negative safe integer.")
    _, tensors = _get_files(path, max_model_bytes)
    tensor = tensors.get(tensor_name)
    if tensor is None:
        raise _error("TENSOR_INVALID", "The requested tensor was not found.", tensor=tensor_name)
    if tensor.dtype not in VALUE_FORMAT and tensor.dtype != "BF16":
        raise _error("OPERATION_UNSUPPORTED", "Statistics do not support this tensor dtype.", dtype=tensor.dtype)

    stride = max(1, math.ceil(tensor.element_count / max_elements))
    offset = seed % stride
    element_size = DTYPE_BYTES[tensor.dtype]
    alignment = math.lcm(element_size, 8)
    chunk_size = min(64 * 1024**2, max(alignment, chunk_bytes // alignment * alignment))
    n = 0
    minimum = math.inf
    maximum = -math.inf
    zero_count = 0
    non_finite = 0

    def selected_values() -> Iterable[float]:
        visited = 0
        try:
            with tensor.location.file.open("rb") as handle:
                handle.seek(tensor.location.data_start + tensor.location.start)
                remaining = tensor.byte_length
                while remaining:
                    amount = min(chunk_size, remaining)
                    amount -= amount % element_size
                    raw = handle.read(amount)
                    if len(raw) != amount:
                        raise _error("MODEL_INVALID", "Tensor payload ended before its declared boundary.", tensor=tensor_name)
                    for local_index, value in enumerate(_decode_values(raw, tensor.dtype)):
                        if (visited + local_index) % stride == offset:
                            yield value
                    elements = amount // element_size
                    visited += elements
                    remaining -= amount
        except OSError as exc:
            raise _error("MODEL_INVALID", "Could not read the requested tensor payload.", tensor=tensor_name, reason=str(exc)) from exc

    for value in selected_values():
        if not math.isfinite(value):
            non_finite += 1
            continue
        n += 1
        minimum = min(minimum, value)
        maximum = max(maximum, value)
        zero_count += value == 0.0
    if n == 0:
        return {
            "tensor": tensor_name, "dtype": tensor.dtype, "shape": list(tensor.shape),
            "elementCount": tensor.element_count, "sampledElementCount": 0,
            "sampling": {"method": "deterministic-stride", "seed": seed, "approximate": tensor.element_count > 0, "stride": stride, "offset": offset},
            "finiteElementCount": 0, "nonFiniteCount": non_finite,
            "minimum": None, "maximum": None, "mean": None, "variance": None,
            "standardDeviation": None, "l1Norm": None, "l2Norm": None,
            "maxAbsoluteValue": None, "zeroCount": 0, "zeroFraction": None, "overflowedStatistics": [],
        }
    max_abs = max(abs(minimum), abs(maximum))
    scale = max_abs if max_abs > 0 else 1.0
    mean_scaled = 0.0
    m2_scaled = 0.0
    sum_abs_scaled = 0.0
    sum_squares_scaled = 0.0
    finite_seen = 0
    for value in selected_values():
        if not math.isfinite(value):
            continue
        normalized = value / scale
        finite_seen += 1
        delta = normalized - mean_scaled
        mean_scaled += delta / finite_seen
        m2_scaled += delta * (normalized - mean_scaled)
        sum_abs_scaled += abs(normalized)
        sum_squares_scaled += normalized * normalized

    def restore_scale(normalized_value: float, power: int = 1) -> float | None:
        try:
            restored = normalized_value * (scale**power)
        except OverflowError:
            return None
        return restored if math.isfinite(restored) else None

    variance_scaled = m2_scaled / n
    variance = restore_scale(variance_scaled, 2)
    standard_deviation = restore_scale(math.sqrt(variance_scaled))
    l1_norm = restore_scale(sum_abs_scaled)
    l2_norm = restore_scale(math.sqrt(sum_squares_scaled))
    overflowed = [
        name for name, value in (
            ("variance", variance), ("standardDeviation", standard_deviation), ("l1Norm", l1_norm), ("l2Norm", l2_norm),
        ) if value is None
    ]
    return {
        "tensor": tensor_name,
        "dtype": tensor.dtype,
        "shape": list(tensor.shape),
        "elementCount": tensor.element_count,
        "sampledElementCount": n + non_finite,
        "sampling": {"method": "deterministic-stride", "seed": seed, "approximate": stride > 1, "stride": stride, "offset": offset},
        "finiteElementCount": n,
        "nonFiniteCount": non_finite,
        "minimum": minimum,
        "maximum": maximum,
        "mean": mean_scaled * scale,
        "variance": variance,
        "standardDeviation": standard_deviation,
        "l1Norm": l1_norm,
        "l2Norm": l2_norm,
        "maxAbsoluteValue": max_abs,
        "zeroCount": zero_count,
        "zeroFraction": zero_count / (n + non_finite),
        "overflowedStatistics": overflowed,
    }
