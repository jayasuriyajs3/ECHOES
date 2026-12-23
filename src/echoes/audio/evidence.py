"""Adaption AI audio validation evidence export and TRAIN-only grouped OOF fold design."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from echoes.vision.evidence import GroupedTrainOutOfFoldPipeline


def export_audio_validation_evidence(
    validation_predictions_csv: Path,
    output_jsonl: Path,
) -> int:
    """Export audio_validation_predictions.csv into structured Adaption evidence JSONL for analysis only.

    Strictly excluded from Adaption AI training. Never fabricates paired image observations.
    """
    df = pd.read_csv(validation_predictions_csv, low_memory=False)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            prob_dist = json.loads(str(r["probability_distribution_json"]))
            rec = {
                "recording_id": str(r["observation_id"]),
                "split_status": "VALIDATION_ANALYSIS_ONLY",
                "eligible_for_adaption_training": False,
                "modality": "audio",
                "predicted_species": str(r["predicted_species"]),
                "top3_predictions": [
                    {"species_code": str(r[sc]), "probability": float(r[pr])}
                    for sc, pr in (("top1_species", "top1_prob"), ("top2_species", "top2_prob"), ("top3_species", "top3_prob"))
                    if pd.notna(r.get(sc)) and str(r.get(sc)).strip() != ""
                ],
                "probability_distribution": prob_dist,
                "prediction_entropy": float(r["prediction_entropy"]),
                "confidence_margin": float(r["confidence_margin"]),
                "ground_truth_species": str(r["ground_truth_species"]),
                "is_correct": bool(r["correct"]),
                "duration_sec": None if pd.isna(r["duration_sec"]) else float(r["duration_sec"]),
                "silence_pct": None if pd.isna(r["silence_pct"]) else float(r["silence_pct"]),
                "clipping_pct": None if pd.isna(r["clipping_pct"]) else float(r["clipping_pct"]),
                "recording_quality_flags": str(r["quality_flags"]),
                "segment_disagreement_score": float(r["segment_disagreement_score"]),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_audio_train_oof_plan(
    audio_train_csv: Path,
    output_csv: Path,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Create a grouped out-of-fold CV plan strictly inside audio_train."""
    oof = GroupedTrainOutOfFoldPipeline(
        train_manifest_csv=audio_train_csv,
        n_splits=n_splits,
        group_col="split_group_id",
    )
    fold_df = oof.generate_fold_plan()
    if not oof.verify_zero_group_leakage(fold_df):
        raise RuntimeError("Grouped OOF plan leaked split_group_id across folds!")
    out = fold_df[["observation_id", "species_code", "split_group_id", "contributor", "oof_fold_id"]]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out
