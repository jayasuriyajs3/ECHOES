"""Fit TRAIN-only RGB image normalization statistics and validate lazy image preprocessing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.preprocessing.image_processor import (  # noqa: E402
    ImagePreprocessConfig,
    fit_training_image_normalization_stats,
)


def run_image_preprocessing(project_root: Path = PROJECT_ROOT) -> dict:
    splits_dir = project_root / "datasets" / "splits"
    processed_dir = project_root / "datasets" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(splits_dir / "image_train.csv", low_memory=False)
    cfg = ImagePreprocessConfig()
    stats = fit_training_image_normalization_stats(
        image_train_df=train_df,
        project_root=project_root,
        cfg=cfg,
    )
    stats_path = processed_dir / "image_normalization_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"Image preprocessing stats (TRAIN-only, n={stats['images_measured']}): "
        f"mean={stats['train_channel_mean_rgb']}, std={stats['train_channel_std_rgb']}"
    )
    return stats


if __name__ == "__main__":
    run_image_preprocessing()
