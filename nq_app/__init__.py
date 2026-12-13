"""NQ coursework application. Keep writable state outside the source tree."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("NQ_STATE", ROOT / "var")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
