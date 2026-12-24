"""Verify runtime model artifacts locally or bootstrap missing files from Hugging Face Hub."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.artifacts import ensure_and_verify_artifacts
from backend.app.config import get_settings


def main() -> int:
    settings = get_settings()
    report = ensure_and_verify_artifacts(settings)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
