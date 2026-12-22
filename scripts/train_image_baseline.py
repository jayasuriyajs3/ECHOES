"""Train Phase 4A EfficientNet-B0 baseline bird image classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.vision.trainer import ImageTrainingConfig, train_image_baseline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ECHOES Phase 4A EfficientNet-B0 baseline.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "trained" / "image_baseline",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = ImageTrainingConfig(
        batch_size=args.batch_size,
        stage1_epochs=args.stage1_epochs,
        max_total_epochs=args.max_epochs,
        early_stopping_patience=args.patience,
    )
    summary = train_image_baseline(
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
