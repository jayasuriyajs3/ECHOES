"""Train Phase 4B EfficientNet-B0 log-mel MIL baseline bird audio classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.audio.trainer import AudioTrainingConfig, train_audio_baseline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ECHOES Phase 4B EfficientNet-B0 audio MIL baseline.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--segments-per-recording", type=int, default=4)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "trained" / "audio_baseline",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = AudioTrainingConfig(
        batch_size=args.batch_size,
        train_segments_per_recording=args.segments_per_recording,
        stage1_epochs=args.stage1_epochs,
        max_total_epochs=args.max_epochs,
        early_stopping_patience=args.patience,
    )
    summary = train_audio_baseline(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        cfg=cfg,
        resume=args.resume,
        pretrained=True,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
