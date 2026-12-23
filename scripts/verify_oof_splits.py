"""Verify Phase 4D OOF plans and export reports/phase4d_leakage_audit.json."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.verification import verify_oof_splits_and_leakage


def main() -> int:
    report_path = PROJECT_ROOT / "reports" / "phase4d_leakage_audit.json"
    audit = verify_oof_splits_and_leakage(PROJECT_ROOT, report_path=report_path)
    print(json.dumps(audit, indent=2))
    if audit["status"] != "PASS":
        print("ERROR: Critical leakage audit failure detected!", file=sys.stderr)
        return 1
    print(f"Saved OOF leakage audit to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
