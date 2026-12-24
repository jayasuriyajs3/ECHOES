"""Calibrate and save Phase 5 open-set prototypes and validation-only thresholds."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.open_set.detector import calibrate_and_save_open_set_config


def main() -> int:
    cfg = calibrate_and_save_open_set_config(PROJECT_ROOT)
    print(json.dumps(cfg, indent=2))
    print("Saved open-set thresholds to configs/open_set_thresholds.json and prototypes to models/open_set/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
