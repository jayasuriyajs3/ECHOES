"""Adaption AI evidence export (validation-only analysis) and TRAIN-only grouped OOF design."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def export_validation_evidence_for_analysis(
    validation_predictions_csv: Path,
    output_jsonl: Path,
) -> int:
    """Convert image_validation_predictions.csv into structured evidence records for analysis only.

    Validation evidence must NEVER be uploaded or mixed into Adaption AI training data.
    """
    df = pd.read_csv(validation_predictions_csv, low_memory=False)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            prob_dist = json.loads(str(r["probability_distribution_json"]))
            rec = {
                "observation_id": str(r["observation_id"]),
                "split_status": "VALIDATION_ANALYSIS_ONLY",
                "eligible_for_adaption_training": False,
                "modality": "image",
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
                "blur_laplacian_var": None if pd.isna(r["blur_laplacian_var"]) else float(r["blur_laplacian_var"]),
                "brightness_mean": None if pd.isna(r["brightness_mean"]) else float(r["brightness_mean"]),
                "quality_flags": str(r["quality_flags"]),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


class GroupedTrainOutOfFoldPipeline:
    """Configurable grouped K-fold pipeline operating strictly inside image_train.

    Designed for Phase 5 Adaption AI instruction-dataset creation so every training
    evidence row carries genuine out-of-fold (non-optimistic) classifier probabilities.
    Does not execute multi-fold GPU training unless run_folds() is explicitly invoked.
    """

    def __init__(
        self,
        train_manifest_csv: Path,
        n_splits: int = 5,
        group_col: str = "split_group_id",
    ) -> None:
        self.df = pd.read_csv(train_manifest_csv, low_memory=False)
        if self.df.empty:
            raise ValueError("Train manifest is empty")
        if "split_status" in self.df.columns:
            non_train = set(self.df["split_status"].dropna().astype(str)) - {"TRAIN"}
            if non_train:
                raise ValueError(
                    f"GroupedTrainOutOfFoldPipeline refuses non-TRAIN splits: {sorted(non_train)}"
                )
        self.n_splits = int(n_splits)
        self.group_col = group_col

    def generate_fold_plan(self) -> pd.DataFrame:
        """Assign deterministic grouped out-of-fold IDs strictly within image_train."""
        groups = self.df[self.group_col].astype(str).to_numpy()
        unique_groups = len(set(groups))
        k = min(self.n_splits, unique_groups)
        if k < 2:
            raise ValueError("Need at least 2 distinct contributor/source groups for OOF CV")

        gkf = GroupKFold(n_splits=k)
        fold_ids = np.full(len(self.df), -1, dtype=int)
        for fold_idx, (_, val_idx) in enumerate(gkf.split(self.df, self.df["species_code"], groups)):
            fold_ids[val_idx] = fold_idx

        out = self.df.copy()
        out["oof_fold_id"] = fold_ids
        return out

    def verify_zero_group_leakage(self, fold_df: pd.DataFrame) -> bool:
        """Verify no group spans multiple OOF folds."""
        grp_folds = fold_df.groupby(self.group_col)["oof_fold_id"].nunique()
        return bool((grp_folds == 1).all())
