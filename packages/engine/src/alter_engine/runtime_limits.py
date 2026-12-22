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
)


def load_runtime_limits() -> dict[str, int | str]:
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
    if any(type(value[key]) is not int or value[key] <= 0 for key in RUNTIME_LIMIT_KEYS[1:]):
        raise ValueError("Shared runtime limits v1 values must be positive integers.")
    if value["maxTotalHeaderBytes"] < value["maxHeaderBytes"]:
        raise ValueError("Shared total header limit is smaller than the per-header limit.")
    return {key: value[key] for key in RUNTIME_LIMIT_KEYS}
