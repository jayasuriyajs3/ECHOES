"""CLI runner for two-column Adaption AI AutoScientist dataset export & validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.final_curator import export_autoscientist_two_column_dataset


def main() -> None:
    report = export_autoscientist_two_column_dataset(project_root=PROJECT_ROOT, write_outputs=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
