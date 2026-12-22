from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info < (3, 12):
    raise RuntimeError(
        "The full native verification suite requires Python 3.12 or newer; "
        "the engine package itself supports Python 3.11 and newer."
    )

ENGINE_SOURCE = Path(__file__).resolve().parents[2] / "packages" / "engine" / "src"
sys.path.insert(0, str(ENGINE_SOURCE))
