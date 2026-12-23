"""Execute 5-fold grouped out-of-fold audio MIL training for Phase 4D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.audio_oof import run_audio_oof_pipeline
from echoes.audio.trainer import AudioTrainingConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 5-fold Audio OOF predictions.")
    parser.add_argument("--force-retrain", action="store_true", help="Ignore existing fold predictions.")
    args = parser.parse_args()

    cfg = AudioTrainingConfig()
    df, summary = run_audio_oof_pipeline(PROJECT_ROOT, cfg=cfg, force_retrain=args.force_retrain)
    print("\n=== AUDIO OOF SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved {len(df)} rows to datasets/adaption/input/audio_oof_evidence.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
