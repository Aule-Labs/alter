"""Load the versioned cross-backend runtime bounds used by new adapters."""

from __future__ import annotations

import json
from importlib.resources import files as package_files
from pathlib import Path

RUNTIME_LIMIT_KEYS = (
    "schemaVersion",
    "maxHeaderBytes",
    "maxTotalHeaderBytes",
    "maxConfigJsonBytes",
    "maxRequestBytes",
    "maxOperationMs",
    "modelMetadata",
)


def load_runtime_limits() -> dict[str, int | str | dict[str, dict[str, int]]]:
    """Read the canonical workspace file, or its wheel-bundled copy after install."""
    source_root = Path(__file__).resolve().parents[4]
    canonical = source_root / "packages" / "shared" / "src" / "runtime-limits.v1.json"
    if canonical.is_file():
        raw = canonical.read_text(encoding="utf-8")
    else:
        raw = package_files("alter_engine").joinpath("runtime-limits.v1.json").read_text(encoding="utf-8")
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != set(RUNTIME_LIMIT_KEYS) or value.get("schemaVersion") != "1.0":
        raise ValueError("Shared runtime limits v1 has an invalid schema or version.")
    if any(type(value[key]) is not int or value[key] <= 0 for key in RUNTIME_LIMIT_KEYS[1:-1]):
        raise ValueError("Shared runtime limits v1 values must be positive integers.")
    if value["maxTotalHeaderBytes"] < value["maxHeaderBytes"]:
        raise ValueError("Shared total header limit is smaller than the per-header limit.")
    metadata = value["modelMetadata"]
    if not isinstance(metadata, dict) or set(metadata) != {"browser", "native"}:
        raise ValueError("Shared runtime limits v1 modelMetadata must define browser and native caps.")
    for backend, limits in metadata.items():
        if not isinstance(limits, dict) or set(limits) != {"maxShards", "maxTensors"}:
            raise ValueError(f"Shared runtime limits v1 {backend} metadata caps are invalid.")
        if any(type(limit) is not int or limit <= 0 for limit in limits.values()):
            raise ValueError(f"Shared runtime limits v1 {backend} metadata caps must be positive integers.")
    return {key: value[key] for key in RUNTIME_LIMIT_KEYS}


def model_metadata_limits(backend: str) -> dict[str, int]:
    """Return validated Safetensors shard/tensor caps for one backend."""
    if backend not in {"browser", "native"}:
        raise ValueError("Metadata limits backend must be 'browser' or 'native'.")
    limits = load_runtime_limits()["modelMetadata"][backend]
    return dict(limits)
