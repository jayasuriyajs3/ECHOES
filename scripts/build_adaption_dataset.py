"""Build combined OOF evidence JSONL and Adaption instruction dataset."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.instruction_builder import (
    build_adaption_instruction_dataset,
    build_combined_oof_evidence,
)


def main() -> int:
    combined_df = build_combined_oof_evidence(PROJECT_ROOT)
    print(f"Built combined_oof_evidence.jsonl with {len(combined_df)} rows.")
    summary = build_adaption_instruction_dataset(PROJECT_ROOT, combined_df=combined_df)
    print("\n=== ADAPTION INSTRUCTION DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
