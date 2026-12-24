"""Evaluation metrics and grouped CV utilities for The Ghost Population."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Weighted L1 calibration gap across equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_p >= lo) & (y_p < hi if i < n_bins - 1 else y_p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def evaluate_occupancy_predictions(
    cal_panel: pd.DataFrame,
    pred_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute proper scoring, discrimination, calibration, and ecological trend metrics on CAL."""
    y_true = cal_panel["occupied"].astype(int).to_numpy()
    y_prob = np.clip(np.asarray(pred_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= 0.5).astype(int)

    df = cal_panel[["site_id", "species_id", "wave", "region", "occupied"]].copy()
    df["pred_prob"] = y_prob

    # Region x Wave occupancy trend error (predicted mean occupancy vs true mean occupancy)
    rw = df.groupby(["region", "wave"], as_index=False).agg(
        true_occ=("occupied", "mean"),
        pred_occ=("pred_prob", "mean"),
    )
    trend_mae = float(np.mean(np.abs(rw["true_occ"] - rw["pred_occ"])))
    trend_rmse = float(np.sqrt(np.mean((rw["true_occ"] - rw["pred_occ"]) ** 2)))

    # Site x Species net trend (W3 - W0) correlation & genuine loss detection
    w0 = df[df["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3 = df[df["wave"] == "W3"].set_index(["site_id", "species_id"])
    true_loss = ((w0["occupied"] == 1) & (w3["occupied"] == 0)).astype(int)
    pred_loss_prob = w0["pred_prob"] * (1.0 - w3["pred_prob"])
    pred_loss_bin = (pred_loss_prob >= 0.35).astype(int)

    loss_auc = float(roc_auc_score(true_loss, pred_loss_prob)) if true_loss.nunique() > 1 else 0.0
    loss_ap = float(average_precision_score(true_loss, pred_loss_prob)) if true_loss.nunique() > 1 else 0.0

    # Regional W3-W0 net shift bias
    reg_delta = {}
    for r in sorted(df["region"].unique()):
        sub = rw[rw["region"] == r].set_index("wave")
        t_delta = float(sub.loc["W3", "true_occ"] - sub.loc["W0", "true_occ"])
        p_delta = float(sub.loc["W3", "pred_occ"] - sub.loc["W0", "pred_occ"])
        reg_delta[r] = {
            "true_w3_minus_w0": round(t_delta, 4),
            "pred_w3_minus_w0": round(p_delta, 4),
            "delta_abs_error": round(abs(t_delta - p_delta), 4),
        }

    return {
        "n_observations": int(len(y_true)),
        "log_loss": round(float(log_loss(y_true, y_prob)), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": round(expected_calibration_error(y_true, y_prob, n_bins=10), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "accuracy_at_05": round(float(accuracy_score(y_true, y_pred)), 5),
        "f1_at_05": round(float(f1_score(y_true, y_pred)), 5),
        "region_wave_trend_mae": round(trend_mae, 5),
        "region_wave_trend_rmse": round(trend_rmse, 5),
        "local_loss_roc_auc": round(loss_auc, 5),
        "local_loss_pr_auc": round(loss_ap, 5),
        "regional_delta_errors": reg_delta,
        "w3_pred_loss_f1_at_035": round(float(f1_score(true_loss, pred_loss_bin)), 5),
    }


def make_site_folds(cal_panel: pd.DataFrame, n_splits: int = 5, seed: int = 2026) -> np.ndarray:
    """Create deterministic region-stratified, site-grouped fold assignments (zero site leakage)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(cal_panel), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(cal_panel, cal_panel["region"], groups=cal_panel["site_id"])
    ):
        folds[val_idx] = fold_idx
    return folds
