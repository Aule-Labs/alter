"""Internal JSON-line entry point for killable remote metadata inspection."""

from __future__ import annotations

import json
import sys
from typing import Any

from .errors import EngineError
from .metadata_reader import _SAFE_URL_OPEN, _inspect_remote_model_metadata


def main() -> None:
    try:
        request = json.load(sys.stdin)
        if not isinstance(request, dict):
            raise EngineError("INVALID_REQUEST", "Remote metadata worker request must be an object.")
        report = _inspect_remote_model_metadata(
            request["configUrl"],
            base_url=request.get("baseUrl"),
            opener=_SAFE_URL_OPEN,
            max_shards=request["maxShards"],
            max_tensors=request["maxTensors"],
            max_header_bytes=request.get("maxHeaderBytes"),
            max_total_header_bytes=request.get("maxTotalHeaderBytes"),
            max_config_bytes=request.get("maxConfigBytes"),
            max_operation_ms=request["maxOperationMs"],
        )
        response: dict[str, Any] = {"ok": True, "report": report}
    except EngineError as exc:
        response = {"ok": False, "error": exc.to_dict()}
    sys.stdout.write(json.dumps(response, separators=(",", ":"), ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
