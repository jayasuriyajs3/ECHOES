"""CLI runner for Phase 10A Adaption AI dataset validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.validator import validate_adaption_dataset


def main() -> None:
    summary = validate_adaption_dataset(project_root=PROJECT_ROOT, write_outputs=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
