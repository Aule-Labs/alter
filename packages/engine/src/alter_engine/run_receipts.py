"""Versioned, hash-backed receipts for future Alter runs.

Receipts describe provenance; they do not rerun a model or establish numerical
reproducibility. The module has no model or tokenizer dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

SCHEMA_VERSION = "1.0"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_HASH_CHUNK_BYTES = 1024 * 1024
_DEVICE_SOURCES = {"measured", "reported", "default", "unknown"}


class RunReceiptError(ValueError):
    """Raised when a receipt is incomplete, inconsistent, or cannot be written."""


def load_run_receipt_schema() -> dict[str, Any]:
    """Load the v1 JSON Schema from the installed package resources."""
    try:
        schema_text = (
            resources.files("alter_engine")
            .joinpath("run-receipt.v1.schema.json")
            .read_text(encoding="utf-8")
        )
        schema = json.loads(schema_text)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise RunReceiptError(
            "The run-receipt v1 JSON Schema is unavailable or invalid."
        ) from exc
    if (
        not isinstance(schema, dict)
        or schema.get("$id")
        != "https://alter.aulelabs.dev/schemas/run-receipt.v1.schema.json"
    ):
        raise RunReceiptError(
            "The run-receipt v1 JSON Schema has an unexpected identity."
        )
    return schema


def _invalid(path: str, reason: str) -> None:
    raise RunReceiptError(f"Invalid run receipt at {path}: {reason}.")


def _object(
    value: Any, path: str, required: set[str], optional: set[str] | None = None
) -> dict[str, Any]:
    if not isinstance(value, dict):
        _invalid(path, "must be an object")
    allowed = required | (optional or set())
    extra = [key for key in value if not isinstance(key, str) or key not in allowed]
    if extra:
        _invalid(path, f"contains unsupported properties {sorted(map(str, extra))[:5]}")
    missing = required - value.keys()
    if missing:
        _invalid(path, f"is missing required properties {sorted(missing)}")
    return value


def _string(value: Any, path: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        _invalid(path, "must be a non-empty string" if nonempty else "must be a string")
    return value


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        _invalid(path, "must be a lowercase SHA-256 digest")
    return value


def _safe_file_label(value: Any, path: str) -> str:
    label = _string(value, path)
    if label in {".", ".."} or "/" in label or "\\" in label:
        _invalid(path, "must be a basename without directory components")
    return label


def _source_label(value: Any, path: str) -> str:
    source = _string(value, path)
    if any(character.isspace() for character in source):
        _invalid(path, "source labels and URIs must not contain whitespace")
    if Path(source).is_absolute() or PureWindowsPath(source).is_absolute():
        _invalid(path, "must not expose a local filesystem path")
    if source.lower().startswith("file:") or re.match(r"^[a-zA-Z]:", source):
        _invalid(path, "must not expose a local filesystem path")
    try:
        parsed = urlsplit(source)
    except ValueError:
        _invalid(path, "URI source is malformed")
    if parsed.scheme:
        if any(character.isspace() for character in source):
            _invalid(path, "URI sources must not contain whitespace")
        if not parsed.path and not parsed.netloc:
            _invalid(path, "URI source must identify a resource")
        if source[len(parsed.scheme) + 1 :].startswith("//") and not parsed.netloc:
            _invalid(path, "URI authority must not be empty")
        return source
    if source in {".", ".."} or "/" in source or "\\" in source:
        _invalid(path, "relative filesystem paths are not valid source labels")
    return source


def _json_value(value: Any, path: str) -> None:
    """Check a nested JSON value and reject NaN, infinities, and Python objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _invalid(path, "must contain only finite numbers")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                _invalid(path, "must use string object keys")
            _json_value(item, f"{path}.{key}")
        return
    _invalid(path, "must contain only JSON-compatible values")


def _utc_datetime(value: Any, path: str) -> datetime:
    text = _string(value, path)
    if not text.endswith(("Z", "+00:00")):
        _invalid(path, "must end in Z or +00:00")
    try:
        parsed = datetime.fromisoformat(
            text[:-1] + "+00:00" if text.endswith("Z") else text
        )
    except ValueError:
        _invalid(path, "must be an ISO-8601 date-time")
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        _invalid(path, "must include the UTC timezone")
    return parsed


def validate_run_receipt(receipt: Any) -> None:
    """Validate the portable v1 receipt contract and its local integrity fields."""
    root = _object(
        receipt,
        "$",
        {
            "schema_version",
            "alter_commit",
            "created_utc",
            "model",
            "prompts",
            "tokenizer",
            "hooks",
            "interventions",
            "seed",
            "sampling_parameters",
            "runtime",
            "device",
            "results",
            "limits_applied",
            "notes",
        },
    )
    if root["schema_version"] != SCHEMA_VERSION:
        _invalid("$.schema_version", f"must equal {SCHEMA_VERSION}")
    commit = _string(root["alter_commit"], "$.alter_commit")
    if not _COMMIT_RE.fullmatch(commit):
        _invalid(
            "$.alter_commit", "must be a full 40- or 64-character lowercase commit hash"
        )
    _utc_datetime(root["created_utc"], "$.created_utc")

    model = _object(
        root["model"],
        "$.model",
        {"source", "file_sha256", "config_sha256", "family_id"},
        {"model_spec"},
    )
    _source_label(model["source"], "$.model.source")
    _string(model["family_id"], "$.model.family_id")
    file_hashes = model["file_sha256"]
    if not isinstance(file_hashes, dict) or not file_hashes:
        _invalid(
            "$.model.file_sha256",
            "must be a non-empty object of file labels to SHA-256 digests",
        )
    for name, digest in file_hashes.items():
        _safe_file_label(name, "$.model.file_sha256 key")
        _sha256(digest, f"$.model.file_sha256.{name}")
    _sha256(model["config_sha256"], "$.model.config_sha256")
    if "model_spec" in model:
        if not isinstance(model["model_spec"], dict):
            _invalid("$.model.model_spec", "must be an object")
        _json_value(model["model_spec"], "$.model.model_spec")

    prompts = root["prompts"]
    if not isinstance(prompts, list) or not prompts:
        _invalid("$.prompts", "must be a non-empty array")
    for index, raw_prompt in enumerate(prompts):
        path = f"$.prompts[{index}]"
        prompt = _object(raw_prompt, path, {"text", "sha256"})
        text = _string(prompt["text"], f"{path}.text", nonempty=False)
        digest = _sha256(prompt["sha256"], f"{path}.sha256")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
            _invalid(f"{path}.sha256", "does not match the prompt text")

    tokenizer = _object(
        root["tokenizer"],
        "$.tokenizer",
        {"name", "revision", "token_counts_per_prompt"},
    )
    _string(tokenizer["name"], "$.tokenizer.name")
    _string(tokenizer["revision"], "$.tokenizer.revision")
    token_counts = tokenizer["token_counts_per_prompt"]
    if not isinstance(token_counts, list) or len(token_counts) != len(prompts):
        _invalid(
            "$.tokenizer.token_counts_per_prompt", "must contain one count per prompt"
        )
    for index, count in enumerate(token_counts):
        if type(count) is not int or count < 0:
            _invalid(
                f"$.tokenizer.token_counts_per_prompt[{index}]",
                "must be a non-negative integer",
            )

    hooks = root["hooks"]
    if not isinstance(hooks, list):
        _invalid("$.hooks", "must be an array")
    for index, raw_hook in enumerate(hooks):
        path = f"$.hooks[{index}]"
        hook = _object(raw_hook, path, {"name", "shape", "dtype"})
        _string(hook["name"], f"{path}.name")
        _string(hook["dtype"], f"{path}.dtype")
        shape = hook["shape"]
        if not isinstance(shape, list) or not shape:
            _invalid(f"{path}.shape", "must contain at least one positive dimension")
        for dimension_index, dimension in enumerate(shape):
            if type(dimension) is not int or dimension < 1:
                _invalid(
                    f"{path}.shape[{dimension_index}]", "must be a positive integer"
                )

    interventions = root["interventions"]
    if not isinstance(interventions, list):
        _invalid("$.interventions", "must be an array")
    for index, intervention in enumerate(interventions):
        if not isinstance(intervention, dict):
            _invalid(f"$.interventions[{index}]", "must be an object")
        _json_value(intervention, f"$.interventions[{index}]")
    seed = root["seed"]
    if seed is not None and (type(seed) is not int or seed < 0):
        _invalid("$.seed", "must be a non-negative integer or null")
    if not isinstance(root["sampling_parameters"], dict):
        _invalid("$.sampling_parameters", "must be an object")
    _json_value(root["sampling_parameters"], "$.sampling_parameters")

    runtime = _object(
        root["runtime"], "$.runtime", {"backend", "compute_dtype", "library_versions"}
    )
    _string(runtime["backend"], "$.runtime.backend")
    _string(runtime["compute_dtype"], "$.runtime.compute_dtype")
    versions = runtime["library_versions"]
    if not isinstance(versions, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in versions.items()
    ):
        _invalid(
            "$.runtime.library_versions",
            "must be an object of library names to version strings",
        )

    device = root["device"]
    if not isinstance(device, dict) or not device:
        _invalid("$.device", "must be a non-empty object of tagged device fields")
    for name, raw_probe in device.items():
        path = f"$.device.{name}"
        _string(name, "$.device key")
        probe = _object(raw_probe, path, {"value", "source"})
        source = _string(probe["source"], f"{path}.source")
        if source not in _DEVICE_SOURCES:
            _invalid(
                f"{path}.source", "must be measured, reported, default, or unknown"
            )
        value = probe["value"]
        if isinstance(value, (dict, list)):
            _invalid(f"{path}.value", "must be a JSON scalar")
        _json_value(value, f"{path}.value")
        if (source == "unknown") != (value is None):
            _invalid(f"{path}.value", "must be null only when source is unknown")

    results = _object(root["results"], "$.results", set(), {"values", "file"})
    if set(results) == {"values"}:
        if not isinstance(results["values"], dict):
            _invalid("$.results.values", "must be an object")
        _json_value(results["values"], "$.results.values")
    elif set(results) == {"file"}:
        result_file = _object(results["file"], "$.results.file", {"name", "sha256"})
        _safe_file_label(result_file["name"], "$.results.file.name")
        _sha256(result_file["sha256"], "$.results.file.sha256")
    else:
        _invalid("$.results", "must contain exactly one of values or file")

    limits = root["limits_applied"]
    if not isinstance(limits, list):
        _invalid("$.limits_applied", "must be an array")
    for index, raw_limit in enumerate(limits):
        path = f"$.limits_applied[{index}]"
        limit = _object(raw_limit, path, {"name", "value"}, {"unit"})
        _string(limit["name"], f"{path}.name")
        if "unit" in limit:
            _string(limit["unit"], f"{path}.unit")
        _json_value(limit["value"], f"{path}.value")

    notes = _string(root["notes"], "$.notes", nonempty=False)
    if len(notes) > 2000:
        _invalid("$.notes", "must be at most 2000 characters")


def _file_sha256(path: Path) -> str:
    try:
        before = path.stat()
        if not path.is_file():
            raise OSError("not a regular file")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
        after = path.stat()
    except OSError as exc:
        raise RunReceiptError(
            f"Required hash could not be computed for {path.name!r}."
        ) from exc
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise RunReceiptError(
            f"File {path.name!r} changed while its required hash was being computed."
        )
    return digest.hexdigest()


def _receipt_file_label(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        raise RunReceiptError(
            "Model file labels must be non-empty basenames without directory components."
        )
    return value


def _build_run_receipt(
    *,
    alter_commit: str,
    created_utc: str,
    model_source: str,
    model_files: Mapping[str, str | Path],
    config_file: str | Path,
    family_id: str,
    prompts: Sequence[str],
    tokenizer_name: str,
    tokenizer_revision: str,
    token_counts_per_prompt: Sequence[int],
    hooks: Sequence[Mapping[str, Any]],
    interventions: Sequence[Mapping[str, Any]],
    seed: int | None,
    sampling_parameters: Mapping[str, Any],
    runtime_backend: str,
    compute_dtype: str,
    library_versions: Mapping[str, str],
    device: Mapping[str, Mapping[str, Any]],
    limits_applied: Sequence[Mapping[str, Any]],
    result_values: Mapping[str, Any] | None = None,
    result_file: str | Path | None = None,
    model_spec: Mapping[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    if not isinstance(model_files, Mapping) or not model_files:
        raise RunReceiptError(
            "At least one model file is required so its hash can be recorded."
        )
    if (result_values is None) == (result_file is None):
        raise RunReceiptError("Provide exactly one of result_values or result_file.")
    file_hashes: dict[str, str] = {}
    for label, file_path in model_files.items():
        safe_label = _receipt_file_label(label)
        if safe_label in file_hashes:
            raise RunReceiptError(f"Duplicate model file label {safe_label!r}.")
        file_hashes[safe_label] = _file_sha256(Path(file_path))
    prompt_records = []
    if isinstance(prompts, (str, bytes)):
        raise RunReceiptError(
            "Prompts must be a sequence of prompt strings, not one string value."
        )
    for prompt in prompts:
        if not isinstance(prompt, str):
            raise RunReceiptError("Prompt values must be strings.")
        prompt_records.append(
            {
                "text": prompt,
                "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
        )
    model: dict[str, Any] = {
        "source": model_source,
        "file_sha256": file_hashes,
        "config_sha256": _file_sha256(Path(config_file)),
        "family_id": family_id,
    }
    if model_spec is not None:
        model["model_spec"] = dict(model_spec)
    results: dict[str, Any]
    if result_file is not None:
        result_path = Path(result_file)
        results = {
            "file": {"name": result_path.name, "sha256": _file_sha256(result_path)}
        }
    else:
        results = {"values": dict(result_values or {})}
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "alter_commit": alter_commit,
        "created_utc": created_utc,
        "model": model,
        "prompts": prompt_records,
        "tokenizer": {
            "name": tokenizer_name,
            "revision": tokenizer_revision,
            "token_counts_per_prompt": list(token_counts_per_prompt),
        },
        "hooks": [dict(hook) for hook in hooks],
        "interventions": [dict(intervention) for intervention in interventions],
        "seed": seed,
        "sampling_parameters": dict(sampling_parameters),
        "runtime": {
            "backend": runtime_backend,
            "compute_dtype": compute_dtype,
            "library_versions": dict(library_versions),
        },
        "device": {name: dict(probe) for name, probe in device.items()},
        "results": results,
        "limits_applied": [dict(limit) for limit in limits_applied],
        "notes": notes,
    }
    return receipt


def write_run_receipt(
    path: str | Path,
    *,
    alter_commit: str,
    created_utc: str,
    model_source: str,
    model_files: Mapping[str, str | Path],
    config_file: str | Path,
    family_id: str,
    prompts: Sequence[str],
    tokenizer_name: str,
    tokenizer_revision: str,
    token_counts_per_prompt: Sequence[int],
    hooks: Sequence[Mapping[str, Any]],
    interventions: Sequence[Mapping[str, Any]],
    seed: int | None,
    sampling_parameters: Mapping[str, Any],
    runtime_backend: str,
    compute_dtype: str,
    library_versions: Mapping[str, str],
    device: Mapping[str, Mapping[str, Any]],
    limits_applied: Sequence[Mapping[str, Any]],
    result_values: Mapping[str, Any] | None = None,
    result_file: str | Path | None = None,
    model_spec: Mapping[str, Any] | None = None,
    notes: str = "",
) -> Path:
    """Build, validate, and exclusively create a JSON receipt at ``path``.

    All model/config/result file digests and prompt digests are computed here.
    The function refuses to write when any required source cannot be hashed.
    Existing destination files are never overwritten.
    """
    if result_file is not None:
        result_path = Path(result_file)
        try:
            destination_parent = Path(path).parent.resolve()
            result_parent = result_path.parent.resolve()
            resolved_result = result_path.resolve()
        except (OSError, RuntimeError) as exc:
            raise RunReceiptError(
                "Result file location could not be resolved safely."
            ) from exc
        if (
            result_parent != destination_parent
            or resolved_result.parent != destination_parent
        ):
            raise RunReceiptError("A result file must be co-located with its receipt.")
    receipt = _build_run_receipt(
        alter_commit=alter_commit,
        created_utc=created_utc,
        model_source=model_source,
        model_files=model_files,
        config_file=config_file,
        family_id=family_id,
        prompts=prompts,
        tokenizer_name=tokenizer_name,
        tokenizer_revision=tokenizer_revision,
        token_counts_per_prompt=token_counts_per_prompt,
        hooks=hooks,
        interventions=interventions,
        seed=seed,
        sampling_parameters=sampling_parameters,
        runtime_backend=runtime_backend,
        compute_dtype=compute_dtype,
        library_versions=library_versions,
        device=device,
        limits_applied=limits_applied,
        result_values=result_values,
        result_file=result_file,
        model_spec=model_spec,
        notes=notes,
    )
    validate_run_receipt(receipt)
    try:
        encoded = (
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RunReceiptError(
            "Receipt contains values that cannot be encoded as finite JSON."
        ) from exc
    destination = Path(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        descriptor = os.open(destination, flags, 0o600)
    except OSError as exc:
        raise RunReceiptError(
            f"Receipt destination {destination.name!r} could not be created exclusively."
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            pass
        raise RunReceiptError(
            f"Receipt destination {destination.name!r} could not be written completely."
        ) from exc
    return destination
