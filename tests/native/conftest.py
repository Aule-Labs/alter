from __future__ import annotations

import sys
from pathlib import Path

ENGINE_SOURCE = Path(__file__).resolve().parents[2] / "packages" / "engine" / "src"
sys.path.insert(0, str(ENGINE_SOURCE))
