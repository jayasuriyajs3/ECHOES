"""Selective prediction, detailed error diagnostics, and cross-modal comparison."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def evaluate_selective_prediction(
    probs: np.ndarray,
    targets: np.ndarray,
    modality: str,
    calibration_state: str,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute coverage, accepted accuracy, rejection rate, and selective risk across thresholds."""
    if thresholds is None:
        thresholds = [round(0.40 + 0.05 * i, 2) for i in range(12)]  # 0.40 .. 0.95

    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = (preds == targets)
    n = len(targets)

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        accepted = confs >= thr
        acc_n = int(accepted.sum())
        rej_n = int(n - acc_n)
        coverage = acc_n / max(1, n)
        rejection_rate = rej_n / max(1, n)
        inc_accepted = int((accepted & (~correct)).sum())
        cor_rejected = int((~accepted & correct).sum())
        accepted_acc = float(correct[accepted].mean()) if acc_n > 0 else None
        selective_risk = (inc_accepted / acc_n) if acc_n > 0 else None

        rows.append(
            {
                "modality": modality,
                "calibration_state": calibration_state,
                "threshold": thr,
                "total_count": n,
                "accepted_count": acc_n,
                "rejected_count": rej_n,
                "coverage": round(coverage, 4),
                "rejection_rate": round(rejection_rate, 4),
                "accepted_accuracy": round(accepted_acc, 4) if accepted_acc is not None else None,
                "selective_risk": round(selective_risk, 4) if selective_risk is not None else None,
                "incorrect_accepted": inc_accepted,
                "correct_rejected": cor_rejected,
            }
        )
    return pd.DataFrame(rows)


def build_cross_modal_comparison(
    image_report_df: pd.DataFrame,
    audio_report_df: pd.DataFrame,
    image_preds_df: pd.DataFrame,
    audio_preds_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare per-species metrics between Image and Audio without pairing unrelated observations."""
    img = image_report_df.set_index("species_code")
    aud = audio_report_df.set_index("species_code")

    rows: list[dict[str, Any]] = []
    for sp in sorted(img.index.tolist()):
        ir = img.loc[sp]
        ar = aud.loc[sp]

        i_sub = image_preds_df[image_preds_df["ground_truth_species"] == sp]
        a_sub = audio_preds_df[audio_preds_df["ground_truth_species"] == sp]
        i_err_high = int(((~i_sub["correct"]) & (i_sub["confidence"] >= 0.70)).sum())
        a_err_high = int(((~a_sub["correct"]) & (a_sub["confidence"] >= 0.70)).sum())

        i_f1 = float(ir["f1_score"])
        a_f1 = float(ar["f1_score"])
        diff = a_f1 - i_f1
        if abs(diff) < 0.02:
            stronger = "COMPARABLE"
        elif diff > 0:
            stronger = "AUDIO"
        else:
            stronger = "IMAGE"

        rows.append(
            {
                "species_code": sp,
                "common_name": ir["common_name"],
                "scientific_name": ir["scientific_name"],
                "image_precision": round(float(ir["precision"]), 4),
                "image_recall": round(float(ir["recall"]), 4),
                "image_f1": round(i_f1, 4),
                "image_support": int(ir["support"]),
                "audio_precision": round(float(ar["precision"]), 4),
                "audio_recall": round(float(ar["recall"]), 4),
                "audio_f1": round(a_f1, 4),
                "audio_support": int(ar["support"]),
                "image_mean_conf": round(float(i_sub["confidence"].mean()), 4),
                "audio_mean_conf": round(float(a_sub["confidence"].mean()), 4),
                "image_high_conf_errors": i_err_high,
                "audio_high_conf_errors": a_err_high,
                "stronger_modality": stronger,
                "f1_diff_audio_minus_image": round(diff, 4),
            }
        )
    return pd.DataFrame(rows)


def analyze_detailed_errors(
    image_preds_df: pd.DataFrame,
    audio_preds_df: pd.DataFrame,
    image_qa_df: pd.DataFrame,
    audio_qa_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute evidence-backed error breakdowns across quality metrics and target species."""
    img_qa = image_qa_df.set_index("observation_id")
    aud_qa = audio_qa_df.set_index("observation_id")

    img = image_preds_df.copy()
    if "blur_laplacian_var" not in img.columns or img["blur_laplacian_var"].isna().all():
        img["blur_laplacian_var"] = img["observation_id"].map(lambda x: img_qa.at[x, "blur_laplacian_var"] if x in img_qa.index else np.nan)
    if "brightness_mean" not in img.columns or img["brightness_mean"].isna().all():
        img["brightness_mean"] = img["observation_id"].map(lambda x: img_qa.at[x, "brightness_mean"] if x in img_qa.index else np.nan)

    aud = audio_preds_df.copy()
    for col in ("duration_sec", "silence_pct", "clipping_pct", "secondary_labels"):
        if col not in aud.columns:
            aud[col] = aud["observation_id"].map(lambda x: aud_qa.at[x, col] if x in aud_qa.index else np.nan)

    def _safe_mean(s: pd.Series) -> float | None:
        v = pd.to_numeric(s, errors="coerce").dropna()
        return round(float(v.mean()), 4) if len(v) else None

    def _bin_stats(df: pd.DataFrame, col: str, bins: list[float], labels: list[str]) -> list[dict[str, Any]]:
        vals = pd.to_numeric(df[col], errors="coerce")
        cats = pd.cut(vals, bins=bins, labels=labels, include_lowest=True)
        out = []
        for lbl in labels:
            sub = df[cats == lbl]
            out.append(
                {
                    "bin": lbl,
                    "count": int(len(sub)),
                    "accuracy": round(float(sub["correct"].mean()), 4) if len(sub) else None,
                    "mean_confidence": round(float(sub["confidence"].mean()), 4) if len(sub) else None,
                }
            )
        return out

    # Target species deep dive (bladro1, houcro1, comior1)
    focus_species = {}
    for sp in ("bladro1", "houcro1", "comior1"):
        i_sp = img[img["ground_truth_species"] == sp]
        a_sp = aud[aud["ground_truth_species"] == sp]
        i_errs = i_sp[~i_sp["correct"]]["predicted_species"].value_counts().to_dict()
        a_errs = a_sp[~a_sp["correct"]]["predicted_species"].value_counts().to_dict()
        focus_species[sp] = {
            "image": {
                "support": int(len(i_sp)),
                "correct": int(i_sp["correct"].sum()),
                "accuracy": round(float(i_sp["correct"].mean()), 4),
                "mean_conf_correct": _safe_mean(i_sp[i_sp["correct"]]["confidence"]),
                "mean_conf_incorrect": _safe_mean(i_sp[~i_sp["correct"]]["confidence"]),
                "mean_blur_correct": _safe_mean(i_sp[i_sp["correct"]]["blur_laplacian_var"]),
                "mean_blur_incorrect": _safe_mean(i_sp[~i_sp["correct"]]["blur_laplacian_var"]),
                "confused_with": {str(k): int(v) for k, v in i_errs.items()},
            },
            "audio": {
                "support": int(len(a_sp)),
                "correct": int(a_sp["correct"].sum()),
                "accuracy": round(float(a_sp["correct"].mean()), 4),
                "mean_conf_correct": _safe_mean(a_sp[a_sp["correct"]]["confidence"]),
                "mean_conf_incorrect": _safe_mean(a_sp[~a_sp["correct"]]["confidence"]),
                "mean_silence_correct": _safe_mean(a_sp[a_sp["correct"]]["silence_pct"]),
                "mean_silence_incorrect": _safe_mean(a_sp[~a_sp["correct"]]["silence_pct"]),
                "mean_dur_correct": _safe_mean(a_sp[a_sp["correct"]]["duration_sec"]),
                "mean_dur_incorrect": _safe_mean(a_sp[~a_sp["correct"]]["duration_sec"]),
                "confused_with": {str(k): int(v) for k, v in a_errs.items()},
            },
        }

    return {
        "image_errors": {
            "total": int(len(img)),
            "incorrect_total": int((~img["correct"]).sum()),
            "incorrect_high_conf_ge_070": int(((~img["correct"]) & (img["confidence"] >= 0.70)).sum()),
            "correct_low_conf_lt_050": int(((img["correct"]) & (img["confidence"] < 0.50)).sum()),
            "mean_entropy_correct": _safe_mean(img[img["correct"]]["prediction_entropy"]),
            "mean_entropy_incorrect": _safe_mean(img[~img["correct"]]["prediction_entropy"]),
            "mean_margin_correct": _safe_mean(img[img["correct"]]["confidence_margin"]),
            "mean_margin_incorrect": _safe_mean(img[~img["correct"]]["confidence_margin"]),
            "blur_bins": _bin_stats(img, "blur_laplacian_var", [0, 100, 500, 1500, 1e9], ["blurry_<100", "moderate_100_500", "sharp_500_1500", "very_sharp_>=1500"]),
            "brightness_bins": _bin_stats(img, "brightness_mean", [0, 60, 110, 170, 255], ["dark_<60", "dim_60_110", "normal_110_170", "bright_>=170"]),
        },
        "audio_errors": {
            "total": int(len(aud)),
            "incorrect_total": int((~aud["correct"]).sum()),
            "incorrect_high_conf_ge_070": int(((~aud["correct"]) & (aud["confidence"] >= 0.70)).sum()),
            "correct_low_conf_lt_050": int(((aud["correct"]) & (aud["confidence"] < 0.50)).sum()),
            "mean_entropy_correct": _safe_mean(aud[aud["correct"]]["prediction_entropy"]),
            "mean_entropy_incorrect": _safe_mean(aud[~aud["correct"]]["prediction_entropy"]),
            "mean_margin_correct": _safe_mean(aud[aud["correct"]]["confidence_margin"]),
            "mean_margin_incorrect": _safe_mean(aud[~aud["correct"]]["confidence_margin"]),
            "silence_bins": _bin_stats(aud, "silence_pct", [0, 10, 30, 50, 100], ["low_0_10%", "mod_10_30%", "elevated_30_50%", "high_>=50%"]),
            "duration_bins": _bin_stats(aud, "duration_sec", [0, 5, 15, 45, 1e6], ["short_<5s", "medium_5_15s", "long_15_45s", "very_long_>=45s"]),
            "clipping_affected": {
                "count": int((pd.to_numeric(aud["clipping_pct"], errors="coerce") >= 0.1).sum()),
                "accuracy": _safe_mean(aud[pd.to_numeric(aud["clipping_pct"], errors="coerce") >= 0.1]["correct"]),
            },
        },
        "focus_species_deep_dive": focus_species,
    }
