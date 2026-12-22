"""Run Phase 3D audio segmentation manifest generation and TRAIN-only mel stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.preprocessing.audio_processor import (  # noqa: E402
    AudioPreprocessConfig,
    build_audio_segments_and_train_stats,
)


def run_audio_preprocessing(project_root: Path = PROJECT_ROOT) -> dict:
    splits_dir = project_root / "datasets" / "splits"
    processed_dir = project_root / "datasets" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    split_dfs = {
        name: pd.read_csv(splits_dir / f"{name}.csv", low_memory=False)
        for name in ("audio_train", "audio_validation", "audio_test", "unfamiliar_audio_test")
        if (splits_dir / f"{name}.csv").is_file()
    }
    audio_qa_df = pd.read_csv(project_root / "reports" / "audio_quality_assessment.csv", low_memory=False)

    cfg = AudioPreprocessConfig()
    seg_df, stats = build_audio_segments_and_train_stats(
        split_dfs=split_dfs,
        audio_qa_df=audio_qa_df,
        project_root=project_root,
        cfg=cfg,
        max_stats_recordings=400,
    )

    seg_csv = splits_dir / "audio_segments_manifest.csv"
    seg_df.to_csv(seg_csv, index=False)
    stats["total_segments"] = int(len(seg_df))
    stats["segments_manifest_path"] = seg_csv.relative_to(project_root).as_posix()

    stats_path = processed_dir / "audio_normalization_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Audio segmentation complete: {len(seg_df)} segments across splits; TRAIN mel mean={stats['log_mel_mean']}, std={stats['log_mel_std']}")
    return stats


if __name__ == "__main__":
    run_audio_preprocessing()
