"""Bounded tensor-header and byte-range sources used by weight analysis.

This module deliberately delegates Safetensors validation and HTTP Range
semantics to the existing engine readers. It keeps only header descriptors in
memory and fetches tensor payload chunks on demand.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse, urlsplit, urlunsplit

from .errors import EngineError
from .metadata_reader import (
    _SAFE_URL_OPEN,
    _index_weight_map,
    _json_object,
    _parse_remote_source,
    _read_remote_file,
    _remaining_timeout,
    _remote_range,
)
from .runtime_limits import load_runtime_limits
from .safetensors import (
    DTYPE_BYTES,
    MAX_HEADER_BYTES,
    MAX_SHARDS,
    MAX_TENSORS,
    MAX_TOTAL_HEADER_BYTES,
    _load_tensors,
    _safe_model_files,
)

_RUNTIME_LIMITS = load_runtime_limits()
MAX_CONFIG_BYTES = int(_RUNTIME_LIMITS["maxConfigJsonBytes"])
MAX_OPERATION_MS = int(_RUNTIME_LIMITS["maxOperationMs"])
DEFAULT_MAX_DECODED_BYTES = 256 * 1024 * 1024
MAX_DECODED_BYTES_CEILING = 256 * 1024 * 1024
DEFAULT_MAX_TENSOR_BYTES = 8 * 1024**3
MAX_TENSOR_BYTES_CEILING = 10 * 1024**3
DEFAULT_MAX_REMOTE_BYTES = 1024**3
MAX_REMOTE_BYTES_CEILING = 10 * 1024**3
MAX_LOCAL_MODEL_BYTES = 10 * 1024**3
MAX_HEAD_SLICES = 25_000


@dataclass(frozen=True)
class AnalysisLimits:
    max_header_bytes: int = MAX_HEADER_BYTES
    max_total_header_bytes: int = MAX_TOTAL_HEADER_BYTES
    max_config_bytes: int = MAX_CONFIG_BYTES
    max_shards: int = MAX_SHARDS
    max_tensors: int = MAX_TENSORS
    max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES
    max_remote_bytes: int = DEFAULT_MAX_REMOTE_BYTES
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES
    max_operation_ms: int = MAX_OPERATION_MS

    def to_dict(
        self, *, bytes_read: int, peak_decoded_bytes: int, selected_tensor_count: int
    ) -> dict[str, int]:
        return {
            "bytesRead": bytes_read,
            "peakDecodedBytes": peak_decoded_bytes,
            "selectedTensorCount": selected_tensor_count,
            "maxHeaderBytes": self.max_header_bytes,
            "maxCombinedHeaderBytes": self.max_total_header_bytes,
            "maxTensorBytes": self.max_tensor_bytes,
            "maxRemoteBytes": self.max_remote_bytes,
            "maxDecodedBytes": self.max_decoded_bytes,
            "maxShards": self.max_shards,
            "maxTensors": self.max_tensors,
            "maxOperationMs": self.max_operation_ms,
            "maxHeadSlices": MAX_HEAD_SLICES,
        }


def analysis_limits(
    value: dict[str, Any] | None, max_remote_bytes: int | None
) -> AnalysisLimits:
    if value is not None and not isinstance(value, dict):
        raise EngineError("INVALID_REQUEST", "limits must be a JSON object.")
    value = {} if value is None else dict(value)
    allowed = {
        "maxHeaderBytes",
        "maxTotalHeaderBytes",
        "maxConfigBytes",
        "maxShards",
        "maxTensors",
        "maxTensorBytes",
        "maxRemoteBytes",
        "maxDecodedBytes",
        "maxMemoryBytes",
        "maxOperationMs",
    }
    unknown = set(value) - allowed
    if unknown:
        raise EngineError(
            "INVALID_REQUEST",
            "Unknown weight-analysis limit.",
            {"limits": sorted(unknown)},
        )
    if max_remote_bytes is not None:
        if "maxRemoteBytes" in value and value["maxRemoteBytes"] != max_remote_bytes:
            raise EngineError(
                "INVALID_REQUEST",
                "max_remote_bytes conflicts with limits.maxRemoteBytes.",
            )
        value["maxRemoteBytes"] = max_remote_bytes
    if (
        "maxMemoryBytes" in value
        and "maxDecodedBytes" in value
        and value["maxMemoryBytes"] != value["maxDecodedBytes"]
    ):
        raise EngineError(
            "INVALID_REQUEST",
            "maxMemoryBytes and maxDecodedBytes must match when both are provided.",
        )
    if "maxMemoryBytes" in value:
        value["maxDecodedBytes"] = value.pop("maxMemoryBytes")

    ceilings = {
        "maxHeaderBytes": MAX_HEADER_BYTES,
        "maxTotalHeaderBytes": MAX_TOTAL_HEADER_BYTES,
        "maxConfigBytes": MAX_CONFIG_BYTES,
        "maxShards": MAX_SHARDS,
        "maxTensors": MAX_TENSORS,
        "maxTensorBytes": MAX_TENSOR_BYTES_CEILING,
        "maxRemoteBytes": MAX_REMOTE_BYTES_CEILING,
        "maxDecodedBytes": MAX_DECODED_BYTES_CEILING,
        "maxOperationMs": MAX_OPERATION_MS,
    }
    defaults = {
        "maxHeaderBytes": MAX_HEADER_BYTES,
        "maxTotalHeaderBytes": MAX_TOTAL_HEADER_BYTES,
        "maxConfigBytes": MAX_CONFIG_BYTES,
        "maxShards": MAX_SHARDS,
        "maxTensors": MAX_TENSORS,
        "maxTensorBytes": DEFAULT_MAX_TENSOR_BYTES,
        "maxRemoteBytes": DEFAULT_MAX_REMOTE_BYTES,
        "maxDecodedBytes": DEFAULT_MAX_DECODED_BYTES,
        "maxOperationMs": MAX_OPERATION_MS,
    }
    checked: dict[str, int] = {}
    for name, ceiling in ceilings.items():
        candidate = value.get(name, defaults[name])
        if type(candidate) is not int or candidate <= 0:
            raise EngineError("INVALID_REQUEST", f"{name} must be a positive integer.")
        if candidate > ceiling:
            raise EngineError(
                "INVALID_REQUEST",
                f"{name} cannot exceed the supported ceiling of {ceiling}.",
            )
        checked[name] = candidate
    return AnalysisLimits(
        max_header_bytes=checked["maxHeaderBytes"],
        max_total_header_bytes=checked["maxTotalHeaderBytes"],
        max_config_bytes=checked["maxConfigBytes"],
        max_shards=checked["maxShards"],
        max_tensors=checked["maxTensors"],
        max_tensor_bytes=checked["maxTensorBytes"],
        max_remote_bytes=checked["maxRemoteBytes"],
        max_decoded_bytes=checked["maxDecodedBytes"],
        max_operation_ms=checked["maxOperationMs"],
    )


@dataclass(frozen=True)
class TensorDescriptor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    byte_length: int
    file_name: str
    payload_offset: int
    file_size: int
    local_path: Path | None = None
    remote_source: _BudgetedRemoteSource | None = None


class _NetworkBudget:
    def __init__(self, maximum: int) -> None:
        self.maximum = maximum
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.maximum - self.used

    def consume(self, count: int) -> None:
        if count < 0 or count > self.remaining:
            raise EngineError(
                "MODEL_TOO_LARGE",
                "Remote weight analysis exceeded its total network-read cap.",
                {
                    "maxRemoteBytes": self.maximum,
                    "bytesRead": self.used,
                    "requestedBytes": count,
                },
            )
        self.used += count


class _BudgetedRemoteSource:
    """Existing strict range reader with a shared byte counter and tiny cache."""

    def __init__(
        self, url: str, name: str, deadline: float, budget: _NetworkBudget
    ) -> None:
        self.url = url
        self.name = name
        self.deadline = deadline
        self.budget = budget
        self.cache: dict[tuple[int, int], bytes] = {}
        self.budget.consume(8)
        try:
            prefix, self.size = _remote_range(url, 0, 8, _SAFE_URL_OPEN, deadline)
        except EngineError as exc:
            raise _remote_range_error(exc) from exc
        self.cache[(0, 8)] = prefix
        self.bytes_read = 8

    def read(self, start: int, end: int) -> bytes:
        _remaining_timeout(self.deadline)
        if start < 0 or end < start or end > self.size:
            raise EngineError(
                "TENSOR_INVALID",
                "Remote Safetensors range is outside the file.",
                {"file": self.name},
            )
        key = (start, end)
        if key in self.cache:
            return self.cache[key]
        requested = end - start
        self.budget.consume(requested)
        try:
            raw, _ = _remote_range(
                self.url, start, end, _SAFE_URL_OPEN, self.deadline, self.size
            )
        except EngineError as exc:
            raise _remote_range_error(exc) from exc
        self.bytes_read += len(raw)
        # Only the prefix and the single header are retained; payload ranges are
        # deliberately not cached so repeated chunks cannot accumulate in RAM.
        if start == 8 and requested <= MAX_HEADER_BYTES:
            self.cache[key] = raw
        return raw

    def read_payload(self, start: int, end: int) -> bytes:
        return self.read(start, end)


@dataclass
class TensorCheckpoint:
    source_report: dict[str, Any]
    config: dict[str, Any]
    tensors: dict[str, TensorDescriptor]
    bytes_read: int = 0
    network_budget: _NetworkBudget | None = None
    metadata_bytes_read: int = 0
    deadline: float | None = None
    warnings: list[dict[str, str]] = field(default_factory=list)

    def actual_bytes_read(self) -> int:
        if self.source_report["kind"] != "http":
            return self.bytes_read
        unique_sources = {
            tensor.remote_source
            for tensor in self.tensors.values()
            if tensor.remote_source is not None
        }
        return self.metadata_bytes_read + sum(
            source.bytes_read for source in unique_sources
        )

    def read_elements(
        self, tensor_name: str, start_element: int, element_count: int
    ) -> bytes:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise EngineError(
                "OPERATION_TIMEOUT", "Weight analysis exceeded its operation deadline."
            )
        tensor = self.tensors[tensor_name]
        width = DTYPE_BYTES[tensor.dtype]
        start = tensor.payload_offset + start_element * width
        byte_count = element_count * width
        end = start + byte_count
        if (
            start < tensor.payload_offset
            or end > tensor.payload_offset + tensor.byte_length
        ):
            raise EngineError(
                "TENSOR_INVALID",
                "Tensor read is outside its declared payload range.",
                {"tensor": tensor_name},
            )
        if tensor.local_path is not None:
            try:
                with tensor.local_path.open("rb") as handle:
                    before = os.fstat(handle.fileno()).st_size
                    if before != tensor.file_size:
                        raise EngineError(
                            "MODEL_INVALID",
                            "A Safetensors shard changed after its header was inspected.",
                            {"file": tensor.file_name},
                        )
                    handle.seek(start)
                    raw = handle.read(byte_count)
                    after = os.fstat(handle.fileno()).st_size
            except EngineError:
                raise
            except OSError as exc:
                raise EngineError(
                    "MODEL_INVALID",
                    "Could not read a selected tensor range.",
                    {"file": tensor.file_name},
                ) from exc
            if before != after or len(raw) != byte_count:
                raise EngineError(
                    "MODEL_INVALID",
                    "A selected tensor range was truncated or changed while being read.",
                    {"file": tensor.file_name},
                )
            self.bytes_read += len(raw)
            return raw
        if tensor.remote_source is None:
            raise EngineError(
                "MODEL_INVALID",
                "Tensor descriptor has no byte source.",
                {"tensor": tensor_name},
            )
        raw = tensor.remote_source.read_payload(start, end)
        self.bytes_read += len(raw)
        return raw


def _remote_fetch_error(exc: EngineError) -> EngineError:
    """Keep metadata size caps while classifying HTTP/config transfer errors."""
    if exc.code in {"OPERATION_TIMEOUT", "MODEL_TOO_LARGE"}:
        return exc
    return EngineError("REMOTE_FETCH_FAILED", str(exc), exc.details)


def _remote_range_error(exc: EngineError) -> EngineError:
    """Range failures are transport errors unless the deadline expired."""
    if exc.code == "OPERATION_TIMEOUT":
        return exc
    return EngineError("REMOTE_FETCH_FAILED", str(exc), exc.details)


class SourceReader:
    """Creates local/HTTP tensor descriptors without reading payload bytes."""

    def __init__(
        self, limits: AnalysisLimits, budget: _NetworkBudget, *, need_config: bool
    ) -> None:
        self.limits = limits
        self.budget = budget
        self.need_config = need_config
        self.deadline = time.monotonic() + limits.max_operation_ms / 1000
        self._current_metadata_bytes = 0

    def open(self, source: str | os.PathLike[str]) -> TensorCheckpoint:
        if isinstance(source, os.PathLike):
            return self._open_local(source)
        if not isinstance(source, str) or not source.strip():
            raise EngineError(
                "INVALID_REQUEST",
                "Checkpoint source must be a non-empty local path or HTTP(S) URL.",
            )
        raw = source.strip()
        if raw.startswith(("http://", "https://")):
            return self._open_remote(raw)
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", raw):
            raise EngineError(
                "INVALID_REQUEST", "Checkpoint URLs must use HTTP or HTTPS."
            )
        return self._open_local(raw)

    def _open_local(self, source: str | os.PathLike[str]) -> TensorCheckpoint:
        selected = Path(source).expanduser()
        if selected.is_file() and selected.name == "model.safetensors.index.json":
            selected = selected.parent
        try:
            files = _safe_model_files(
                selected,
                MAX_LOCAL_MODEL_BYTES,
                max_shards=self.limits.max_shards,
                max_tensors=self.limits.max_tensors,
                max_config_bytes=self.limits.max_config_bytes,
            )
            self._check_local_header_caps(files.shards)
            tensors = _load_tensors(
                files,
                max_shards=self.limits.max_shards,
                max_tensors=self.limits.max_tensors,
                max_header_bytes=self.limits.max_header_bytes,
                max_total_header_bytes=self.limits.max_total_header_bytes,
            )
        except EngineError as exc:
            if _is_limit_error(exc):
                raise EngineError("MODEL_TOO_LARGE", str(exc), exc.details) from exc
            raise
        except (OSError, ValueError) as exc:
            raise EngineError(
                "MODEL_INVALID",
                "Could not inspect local Safetensors headers.",
                {"reason": str(exc)},
            ) from exc
        _remaining_timeout(self.deadline)
        header_digests: list[str] = []
        header_lengths: dict[Path, int] = {}
        # `_load_tensors` already applied the shared parser limits and validated
        # the index-to-shard mapping. Re-read each bounded header only to hash
        # the exact bytes for report provenance.
        for info in tensors.values():
            location = info.location
            if location.file in header_lengths:
                continue
            try:
                with location.file.open("rb") as handle:
                    before = os.fstat(handle.fileno()).st_size
                    prefix = handle.read(8)
                    if len(prefix) != 8:
                        raise EngineError(
                            "MODEL_INVALID",
                            "Safetensors header prefix is truncated.",
                            {"file": location.file.name},
                        )
                    header_length = struct.unpack("<Q", prefix)[0]
                    if (
                        header_length > self.limits.max_header_bytes
                        or header_length > before - 8
                    ):
                        raise EngineError(
                            "MODEL_INVALID",
                            "Safetensors header is invalid or exceeds the configured limit.",
                            {"file": location.file.name},
                        )
                    header = handle.read(header_length)
                    after = os.fstat(handle.fileno()).st_size
            except EngineError:
                raise
            except OSError as exc:
                raise EngineError(
                    "MODEL_INVALID",
                    "Could not hash Safetensors header bytes.",
                    {"file": location.file.name},
                ) from exc
            if before != after or len(header) != header_length:
                raise EngineError(
                    "MODEL_INVALID",
                    "Safetensors shard changed while hashing its header.",
                    {"file": location.file.name},
                )
            header_lengths[location.file] = header_length
            header_digests.append(hashlib.sha256(prefix + header).hexdigest())
        if sum(header_lengths.values()) > self.limits.max_total_header_bytes:
            raise EngineError(
                "MODEL_INVALID",
                "Combined Safetensors headers exceed the configured limit.",
            )
        config_sha: str | None = None
        config: dict[str, Any] = dict(files.config)
        # Header-cap preflight, `_load_tensors` preflight, parsing, and hashing
        # read 32 prefix bytes plus two full header bodies per shard.
        bytes_read = sum(32 + 2 * header_len for header_len in header_lengths.values())
        if selected.is_dir():
            config_path = selected / "config.json"
            try:
                config_bytes = config_path.read_bytes()
                if len(config_bytes) > self.limits.max_config_bytes:
                    raise EngineError(
                        "MODEL_TOO_LARGE",
                        "config.json exceeds the configured parsing limit.",
                    )
                config_sha = hashlib.sha256(config_bytes).hexdigest()
                bytes_read += (
                    len(config_bytes) * 2
                )  # `_safe_model_files` plus this exact-byte hash read.
            except EngineError:
                raise
            except OSError as exc:
                raise EngineError(
                    "MODEL_INVALID", "Could not hash config.json."
                ) from exc
            index_path = selected / "model.safetensors.index.json"
            if index_path.is_file():
                bytes_read += index_path.stat().st_size
        elif self.need_config:
            config_path = selected.parent / "config.json"
            if config_path.is_file() and not config_path.is_symlink():
                try:
                    config_bytes = config_path.read_bytes()
                    if len(config_bytes) > self.limits.max_config_bytes:
                        raise EngineError(
                            "MODEL_TOO_LARGE",
                            "config.json exceeds the configured parsing limit.",
                        )
                    config = _json_object(config_bytes, "config.json")
                    config_sha = hashlib.sha256(config_bytes).hexdigest()
                    bytes_read += len(config_bytes)
                except EngineError:
                    raise
                except OSError as exc:
                    raise EngineError(
                        "MODEL_INVALID", "Could not read adjacent config.json."
                    ) from exc
        if (
            len(header_lengths) > self.limits.max_shards
            or len(tensors) > self.limits.max_tensors
        ):
            raise EngineError(
                "MODEL_TOO_LARGE",
                "Local checkpoint exceeds its shard or tensor count cap.",
            )
        descriptors: dict[str, TensorDescriptor] = {}
        for name, info in tensors.items():
            descriptors[name] = TensorDescriptor(
                name=name,
                shape=info.shape,
                dtype=info.dtype,
                byte_length=info.byte_length,
                file_name=info.location.file.relative_to(files.root).as_posix()
                if info.location.file.is_relative_to(files.root)
                else info.location.file.name,
                payload_offset=info.location.data_start + info.location.start,
                file_size=info.location.file.stat().st_size,
                local_path=info.location.file,
            )
        location = selected.resolve()
        return TensorCheckpoint(
            source_report={
                "kind": "local",
                "location": str(location),
                **({"configSha256": config_sha} if config_sha is not None else {}),
                "headerSha256": header_digests,
                "shardCount": len(header_lengths),
            },
            config=config,
            tensors=descriptors,
            bytes_read=bytes_read,
            deadline=self.deadline,
        )

    def _fetch_remote_json(
        self, url: str, label: str, *, optional: bool = False
    ) -> bytes | None:
        remaining = self.budget.remaining
        if remaining <= 0:
            raise EngineError(
                "MODEL_TOO_LARGE",
                "Remote weight analysis exceeded its total network-read cap.",
                {"maxRemoteBytes": self.budget.maximum},
            )
        try:
            raw, status = _read_remote_file(
                url,
                min(self.limits.max_config_bytes, remaining),
                label,
                _SAFE_URL_OPEN,
                self.deadline,
                allow_missing=optional,
            )
        except EngineError as exc:
            mapped = _remote_fetch_error(exc)
            if mapped is exc:
                raise
            raise mapped from exc
        if status == 404:
            return None
        if raw is None:
            raise EngineError("REMOTE_FETCH_FAILED", f"Could not fetch remote {label}.")
        self.budget.consume(len(raw))
        self._current_metadata_bytes += len(raw)
        return raw

    def _check_local_header_caps(self, shards: tuple[Path, ...]) -> None:
        total = 0
        for path in shards:
            try:
                size = path.stat().st_size
                with path.open("rb") as handle:
                    prefix = handle.read(8)
            except OSError as exc:
                raise EngineError(
                    "MODEL_INVALID",
                    "Could not read a Safetensors shard header prefix.",
                    {"file": path.name},
                ) from exc
            if len(prefix) != 8 or size < 8:
                continue  # Let the shared parser report the malformed input.
            header_length = struct.unpack("<Q", prefix)[0]
            if header_length > size - 8:
                continue  # A malformed length remains an input error, not a cap.
            if header_length > self.limits.max_header_bytes:
                raise EngineError(
                    "MODEL_TOO_LARGE",
                    "Safetensors header exceeds the configured limit.",
                    {
                        "file": path.name,
                        "headerBytes": header_length,
                        "maxHeaderBytes": self.limits.max_header_bytes,
                    },
                )
            total += header_length
        if total > self.limits.max_total_header_bytes:
            raise EngineError(
                "MODEL_TOO_LARGE",
                "Combined Safetensors headers exceed the configured limit.",
                {
                    "headerBytes": total,
                    "maxCombinedHeaderBytes": self.limits.max_total_header_bytes,
                },
            )

    def _open_remote(self, url: str) -> TensorCheckpoint:
        parsed = urlparse(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
        ):
            raise EngineError(
                "INVALID_REQUEST",
                "Checkpoint URL must be an absolute HTTP(S) URL without embedded credentials.",
            )
        if parsed.fragment:
            raise EngineError(
                "INVALID_REQUEST", "Checkpoint URL must not include a fragment."
            )
        filename = parsed.path.rsplit("/", 1)[-1]
        is_index = filename == "model.safetensors.index.json"
        if not is_index and not filename.endswith(".safetensors"):
            raise EngineError(
                "INVALID_REQUEST",
                "Remote source must name a .safetensors file or model.safetensors.index.json.",
            )
        path_parent = parsed.path.rsplit("/", 1)[0] + "/"
        base = urlunsplit((parsed.scheme, parsed.netloc, path_parent, "", ""))
        self._current_metadata_bytes = 0
        config_url = urljoin(base, "config.json")
        config_bytes = (
            self._fetch_remote_json(config_url, "config.json", optional=True)
            if self.need_config and not parsed.query
            else None
        )
        config: dict[str, Any] = {}
        config_sha: str | None = None
        if config_bytes is not None:
            config = _json_object(config_bytes, "config.json")
            config_sha = hashlib.sha256(config_bytes).hexdigest()
        index_bytes: bytes | None = None
        if is_index:
            index_bytes = self._fetch_remote_json(url, "model.safetensors.index.json")
            if index_bytes is None:
                raise EngineError(
                    "REMOTE_FETCH_FAILED", "Remote Safetensors index is missing."
                )
            weight_map = _index_weight_map(
                _json_object(index_bytes, "model.safetensors.index.json"),
                self.limits.max_tensors,
            )
            names = sorted(set(weight_map.values()))
        else:
            weight_map = None
            names = [filename]
        if len(names) > self.limits.max_shards:
            raise EngineError(
                "MODEL_TOO_LARGE",
                "Remote checkpoint exceeds its shard-count cap.",
                {"shardCount": len(names), "maxShards": self.limits.max_shards},
            )
        header_total = 0
        descriptors: dict[str, TensorDescriptor] = {}
        header_digests: list[str] = []
        header_file_names: dict[str, str] = {}
        for name in names:
            # Restrict shard names to plain, relative file names. This also
            # blocks percent-encoded traversal and URL authority overrides.
            if (
                not isinstance(name, str)
                or not name
                or name.startswith(("/", "\\"))
                or "\\" in name
                or any(part in {"", ".", ".."} for part in name.split("/"))
                or any(
                    re.fullmatch(r"[A-Za-z0-9._-]+", part) is None
                    for part in name.split("/")
                )
            ):
                raise EngineError(
                    "MODEL_INVALID", "Remote index contains an unsafe shard path."
                )
            shard_url = (
                url
                if not is_index
                else urljoin(base, "/".join(quote(part) for part in name.split("/")))
            )
            shard_parts = urlparse(shard_url)
            if (
                shard_parts.scheme != parsed.scheme
                or shard_parts.netloc != parsed.netloc
            ):
                raise EngineError(
                    "MODEL_INVALID",
                    "Remote index shard must remain on the index origin.",
                )
            source = _BudgetedRemoteSource(shard_url, name, self.deadline, self.budget)
            try:
                if 8 < source.size:
                    prefix = source.read(0, 8)
                    header_length = struct.unpack("<Q", prefix)[0]
                    if (
                        header_length <= source.size - 8
                        and header_length > self.limits.max_header_bytes
                    ):
                        raise EngineError(
                            "MODEL_TOO_LARGE",
                            "Remote Safetensors header exceeds the configured limit.",
                            {
                                "file": name,
                                "headerBytes": header_length,
                                "maxHeaderBytes": self.limits.max_header_bytes,
                            },
                        )
                rows, header_bytes = _parse_remote_source(
                    source,
                    self.limits.max_header_bytes,
                    self.limits.max_tensors - len(descriptors),
                )
            except EngineError as exc:
                if exc.code in {"MODEL_INVALID", "TENSOR_INVALID", "MODEL_TOO_LARGE"}:
                    raise
                raise EngineError("REMOTE_FETCH_FAILED", str(exc), exc.details) from exc
            header_total += len(header_bytes) - 8
            if header_total > self.limits.max_total_header_bytes:
                raise EngineError(
                    "MODEL_TOO_LARGE",
                    "Remote checkpoint combined headers exceed the configured limit.",
                    {
                        "headerBytes": header_total,
                        "maxTotalHeaderBytes": self.limits.max_total_header_bytes,
                    },
                )
            header_digests.append(hashlib.sha256(header_bytes).hexdigest())
            for row in rows:
                if row["name"] in descriptors:
                    raise EngineError(
                        "TENSOR_INVALID",
                        "Tensor names are duplicated across remote shards.",
                        {"tensor": row["name"]},
                    )
                descriptors[row["name"]] = TensorDescriptor(
                    name=row["name"],
                    shape=tuple(row["shape"]),
                    dtype=row["dtype"],
                    byte_length=row["byteLength"],
                    file_name=name,
                    payload_offset=8 + len(header_bytes) - 8 + row["start"],
                    file_size=source.size,
                    remote_source=source,
                )
                header_file_names[row["name"]] = name
        if weight_map is not None:
            if set(weight_map) != set(descriptors):
                raise EngineError(
                    "TENSOR_INVALID",
                    "Remote Safetensors index entries do not match parsed shard headers.",
                )
            for name, shard_name in weight_map.items():
                if header_file_names.get(name) != shard_name:
                    raise EngineError(
                        "TENSOR_INVALID",
                        "Remote index maps a tensor to the wrong shard.",
                        {"tensor": name},
                    )
        if len(descriptors) > self.limits.max_tensors:
            raise EngineError(
                "MODEL_TOO_LARGE", "Remote checkpoint exceeds its tensor-count cap."
            )
        location = _redact_url(url)
        return TensorCheckpoint(
            source_report={
                "kind": "http",
                "location": location,
                **({"configSha256": config_sha} if config_sha is not None else {}),
                "headerSha256": header_digests,
                "shardCount": len(names),
            },
            config=config,
            tensors=descriptors,
            network_budget=self.budget,
            metadata_bytes_read=self._current_metadata_bytes,
            deadline=self.deadline,
        )


def _redact_url(url: str) -> str:
    parsed = urlsplit(url)
    hostname = parsed.hostname or ""
    if parsed.port is not None:
        hostname = f"{hostname}:{parsed.port}"
    # Query strings can contain pre-signed credentials. Keep the source route,
    # but never persist query, fragment, username, or password in a report.
    return urlunsplit((parsed.scheme, hostname, parsed.path, "", ""))


def _is_limit_error(exc: EngineError) -> bool:
    message = exc.message.lower()
    return (
        exc.code == "MODEL_TOO_LARGE"
        or "shard limit" in message
        or "shard-count cap" in message
        or "tensor limit" in message
        or "tensor-count cap" in message
        or ("exceeds the" in message and "byte parsing limit" in message)
    )


def open_sources(
    sources: tuple[str | os.PathLike[str], ...],
    limits: AnalysisLimits,
    *,
    need_config: bool = False,
) -> tuple[TensorCheckpoint, ...]:
    budget = _NetworkBudget(limits.max_remote_bytes)
    reader = SourceReader(limits, budget, need_config=need_config)
    checkpoints = tuple(reader.open(source) for source in sources)
    if budget.used > limits.max_remote_bytes:
        raise EngineError(
            "MODEL_TOO_LARGE",
            "Remote weight analysis exceeded its total network-read cap.",
        )
    return checkpoints
