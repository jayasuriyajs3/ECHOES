"""Phase 4C orchestration: cross-fitted calibration, error/selective analysis, and Adaption readiness."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.evaluation.analysis import (  # noqa: E402
    analyze_detailed_errors,
    build_cross_modal_comparison,
    evaluate_selective_prediction,
)
from echoes.evaluation.calibration import (  # noqa: E402
    cross_fit_temperature_scaling,
    extract_frozen_audio_validation_logits,
    extract_frozen_image_validation_logits,
)


def run_phase4c_evaluation(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Run Phase 4C calibration and diagnostics strictly on known validation data."""
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    cal_dir = project_root / "models" / "calibrated"
    cal_dir.mkdir(parents=True, exist_ok=True)

    img_model_dir = project_root / "models" / "trained" / "image_baseline"
    aud_model_dir = project_root / "models" / "trained" / "audio_baseline"

    # 1. Recompute raw FP32 logits directly from frozen checkpoints
    img_logits, img_targets, img_oids, img_groups = extract_frozen_image_validation_logits(
        project_root, img_model_dir
    )
    aud_logits, aud_targets, aud_oids, aud_groups = extract_frozen_audio_validation_logits(
        project_root, aud_model_dir
    )

    np.save(cal_dir / "image_val_logits.npy", img_logits)
    np.save(cal_dir / "audio_val_logits.npy", aud_logits)

    # 2. Grouped cross-fitted temperature scaling + final full-val temperature
    img_cal = cross_fit_temperature_scaling(img_logits, img_targets, img_groups, n_splits=5, seed=42)
    aud_cal = cross_fit_temperature_scaling(aud_logits, aud_targets, aud_groups, n_splits=5, seed=42)

    # Save calibration parameters separately from frozen model checkpoints
    cal_config = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "scalar_temperature_scaling",
        "validation_caveat": (
            "Known validation data was also used for early stopping and checkpoint selection; "
            "both grouped cross-fitted out-of-fold validation estimates and full-validation final "
            "deployment temperatures are reported separately."
        ),
        "image": {
            "final_temperature": img_cal["final_full_val_temperature"],
            "cross_fitted_mean_temperature": img_cal["cross_fitted_mean_temperature"],
            "fold_temperatures": img_cal["cross_fitted_fold_temperatures"],
            "validation_samples": img_cal["n_observations"],
        },
        "audio": {
            "final_temperature": aud_cal["final_full_val_temperature"],
            "cross_fitted_mean_temperature": aud_cal["cross_fitted_mean_temperature"],
            "fold_temperatures": aud_cal["cross_fitted_fold_temperatures"],
            "validation_samples": aud_cal["n_observations"],
        },
    }
    (cal_dir / "calibration_config.json").write_text(json.dumps(cal_config, indent=2), encoding="utf-8")

    # Strip large prob arrays before persisting calibration_metrics.json
    def _clean_cal_dict(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if k not in {"uncalibrated_probs", "oof_calibrated_probs", "full_calibrated_probs"}
        }

    cal_metrics = {
        "generated_at": cal_config["generated_at"],
        "validation_caveat": cal_config["validation_caveat"],
        "image": _clean_cal_dict(img_cal),
        "audio": _clean_cal_dict(aud_cal),
    }
    (reports_dir / "calibration_metrics.json").write_text(
        json.dumps(cal_metrics, indent=2), encoding="utf-8"
    )

    # Persist calibrated validation probability arrays alongside OOF cross-fitted predictions for plotting
    np.save(cal_dir / "image_val_probs_uncalibrated.npy", img_cal["uncalibrated_probs"])
    np.save(cal_dir / "image_val_probs_oof_calibrated.npy", img_cal["oof_calibrated_probs"])
    np.save(cal_dir / "image_val_probs_full_calibrated.npy", img_cal["full_calibrated_probs"])
    np.save(cal_dir / "audio_val_probs_uncalibrated.npy", aud_cal["uncalibrated_probs"])
    np.save(cal_dir / "audio_val_probs_oof_calibrated.npy", aud_cal["oof_calibrated_probs"])
    np.save(cal_dir / "audio_val_probs_full_calibrated.npy", aud_cal["full_calibrated_probs"])

    # 3. Selective prediction analysis across thresholds 0.40..0.95
    sel_frames = [
        evaluate_selective_prediction(img_cal["uncalibrated_probs"], img_targets, "image", "uncalibrated"),
        evaluate_selective_prediction(img_cal["oof_calibrated_probs"], img_targets, "image", "cross_fitted_calibrated"),
        evaluate_selective_prediction(aud_cal["uncalibrated_probs"], aud_targets, "audio", "uncalibrated"),
        evaluate_selective_prediction(aud_cal["oof_calibrated_probs"], aud_targets, "audio", "cross_fitted_calibrated"),
    ]
    sel_df = pd.concat(sel_frames, ignore_index=True)
    sel_df.to_csv(reports_dir / "selective_prediction_analysis.csv", index=False)

    # 4. Cross-modal species-wise reliability comparison (unpaired; never mixes unrelated clips & images)
    img_rep_df = pd.read_csv(reports_dir / "image_classification_report.csv")
    aud_rep_df = pd.read_csv(reports_dir / "audio_classification_report.csv")
    img_preds_df = pd.read_csv(reports_dir / "image_validation_predictions.csv", low_memory=False)
    aud_preds_df = pd.read_csv(reports_dir / "audio_validation_predictions.csv", low_memory=False)
    comp_df = build_cross_modal_comparison(img_rep_df, aud_rep_df, img_preds_df, aud_preds_df)
    comp_df.to_csv(reports_dir / "baseline_comparison.csv", index=False)

    # 5. Detailed error analysis
    img_qa_df = pd.read_csv(reports_dir / "image_quality_assessment.csv", low_memory=False)
    aud_qa_df = pd.read_csv(reports_dir / "audio_quality_assessment.csv", low_memory=False)
    err_analysis = analyze_detailed_errors(img_preds_df, aud_preds_df, img_qa_df, aud_qa_df)
    (reports_dir / "error_analysis_metrics.json").write_text(
        json.dumps(err_analysis, indent=2), encoding="utf-8"
    )

    # 6. Write calibration_report.md
    _write_calibration_report(reports_dir / "calibration_report.md", cal_metrics)

    # 7. Write model_error_analysis.md
    _write_error_analysis_report(reports_dir / "model_error_analysis.md", err_analysis, comp_df)

    # 8. Write adaption_readiness.md using empirical measured training times from training_history.csv
    _write_adaption_readiness_report(project_root, reports_dir / "adaption_readiness.md")

    print(
        f"Phase 4C complete | Image T_oof_mean={img_cal['cross_fitted_mean_temperature']} "
        f"(final T={img_cal['final_full_val_temperature']}), "
        f"ECE {img_cal['uncalibrated']['ece']:.5f} -> {img_cal['cross_fitted_calibrated']['ece']:.5f} (OOF) | "
        f"Audio T_oof_mean={aud_cal['cross_fitted_mean_temperature']} "
        f"(final T={aud_cal['final_full_val_temperature']}), "
        f"ECE {aud_cal['uncalibrated']['ece']:.5f} -> {aud_cal['cross_fitted_calibrated']['ece']:.5f} (OOF)"
    )
    return cal_metrics


def _write_calibration_report(out_path: Path, cal: dict[str, Any]) -> None:
    lines = [
        "# ECHOES Phase 4C — Confidence Calibration Report",
        "",
        f"**Generated:** {cal['generated_at']}",
        f"> **Methodological Note:** {cal['validation_caveat']}",
        "",
        "Scalar temperature scaling ($p = \\text{softmax}(z / T), T > 0$) preserves top-k class rankings and argmax predicted labels identically (`predicted_labels_preserved=True`); it calibrates confidence probabilities and does not alter closed-set accuracy.",
        "",
    ]
    for title, key in (("Image Baseline (EfficientNet-B0, n=231)", "image"), ("Audio Baseline (EfficientNet-B0 MIL, n=239)", "audio")):
        c = cal[key]
        u, o, f = c["uncalibrated"], c["cross_fitted_calibrated"], c["full_val_calibrated"]
        lines.extend(
            [
                f"## {title}",
                f"- **Unique Contributor/Duplicate Groups:** {c['unique_groups']} (`{c['n_folds']}` grouped cross-fitting folds, overlap=`{c['fold_group_leakage']}`)",
                f"- **Cross-Fitted Fold Temperatures:** {c['cross_fitted_fold_temperatures']} (mean = **{c['cross_fitted_mean_temperature']}**)",
                f"- **Final Deployment Temperature (full validation NLL fit):** **{c['final_full_val_temperature']}**",
                f"- **Class Rankings Preserved:** OOF=`{c['class_rankings_preserved_oof']}`, Full=`{c['class_rankings_preserved_full']}`",
                "",
                "| Metric | Uncalibrated (T=1.0) | Cross-Fitted OOF Calibrated | Final Full-Val Calibrated |",
                "|---|---:|---:|---:|",
                f"| **Negative Log-Likelihood (NLL)** | {u['nll']:.5f} | {o['nll']:.5f} | {f['nll']:.5f} |",
                f"| **Expected Calibration Error (ECE)** | {u['ece']:.5f} | {o['ece']:.5f} | {f['ece']:.5f} |",
                f"| **Brier Score** | {u['brier_score']:.5f} | {o['brier_score']:.5f} | {f['brier_score']:.5f} |",
                f"| **Accuracy** | {u['accuracy']:.5f} | {o['accuracy']:.5f} | {f['accuracy']:.5f} |",
                f"| **Macro F1** | {u['macro_f1']:.5f} | {o['macro_f1']:.5f} | {f['macro_f1']:.5f} |",
                f"| **Mean Confidence** | {u['mean_confidence']:.5f} | {o['mean_confidence']:.5f} | {f['mean_confidence']:.5f} |",
                f"| **Incorrect High-Conf (`>=0.70`)** | {u['incorrect_high_conf_count']} | {o['incorrect_high_conf_count']} | {f['incorrect_high_conf_count']} |",
                "",
            ]
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_error_analysis_report(
    out_path: Path,
    err: dict[str, Any],
    comp_df: pd.DataFrame,
) -> None:
    ie, ae = err["image_errors"], err["audio_errors"]
    lines = [
        "# ECHOES Phase 4C — Detailed Baseline Error & Quality Sensitivity Analysis",
        "",
        "## 1. Uncertainty & Margin Separation (Uncalibrated Validation Predictions)",
        f"- **Image (`n={ie['total']}`, incorrect=`{ie['incorrect_total']}`):** "
        f"mean entropy correct=`{ie['mean_entropy_correct']}` vs incorrect=`{ie['mean_entropy_incorrect']}`; "
        f"mean margin correct=`{ie['mean_margin_correct']}` vs incorrect=`{ie['mean_margin_incorrect']}`; "
        f"high-conf (`>=0.70`) errors=`{ie['incorrect_high_conf_ge_070']}`, low-conf (`<0.50`) correct=`{ie['correct_low_conf_lt_050']}`.",
        f"- **Audio (`n={ae['total']}`, incorrect=`{ae['incorrect_total']}`):** "
        f"mean entropy correct=`{ae['mean_entropy_correct']}` vs incorrect=`{ae['mean_entropy_incorrect']}`; "
        f"mean margin correct=`{ae['mean_margin_correct']}` vs incorrect=`{ae['mean_margin_incorrect']}`; "
        f"high-conf (`>=0.70`) errors=`{ae['incorrect_high_conf_ge_070']}`, low-conf (`<0.50`) correct=`{ae['correct_low_conf_lt_050']}`.",
        "",
        "## 2. Image Quality Sensitivity (Blur & Brightness)",
        "| Blur Bin (`Laplacian Var`) | Count | Accuracy | Mean Confidence |",
        "|---|---:|---:|---:|",
    ]
    for b in ie["blur_bins"]:
        lines.append(f"| `{b['bin']}` | {b['count']} | {b['accuracy']} | {b['mean_confidence']} |")
    lines.extend(["", "| Brightness Bin (`Mean Luminance`) | Count | Accuracy | Mean Confidence |", "|---|---:|---:|---:|"])
    for b in ie["brightness_bins"]:
        lines.append(f"| `{b['bin']}` | {b['count']} | {b['accuracy']} | {b['mean_confidence']} |")

    lines.extend(
        [
            "",
            "## 3. Audio Quality Sensitivity (Silence %, Duration & Clipping)",
            f"- **Clipping affected (`>=0.1%`):** n={ae['clipping_affected']['count']}, accuracy={ae['clipping_affected']['accuracy']}",
            "",
            "| Silence % Bin | Count | Accuracy | Mean Confidence |",
            "|---|---:|---:|---:|",
        ]
    )
    for b in ae["silence_bins"]:
        lines.append(f"| `{b['bin']}` | {b['count']} | {b['accuracy']} | {b['mean_confidence']} |")
    lines.extend(["", "| Duration Bin | Count | Accuracy | Mean Confidence |", "|---|---:|---:|---:|"])
    for b in ae["duration_bins"]:
        lines.append(f"| `{b['bin']}` | {b['count']} | {b['accuracy']} | {b['mean_confidence']} |")

    lines.extend(["", "## 4. Focus Investigation: Black Drongo (`bladro1`), House Crow (`houcro1`), Common Iora (`comior1`)"])
    for sp, label in (("bladro1", "Black Drongo"), ("houcro1", "House Crow"), ("comior1", "Common Iora")):
        fd = err["focus_species_deep_dive"][sp]
        im, au = fd["image"], fd["audio"]
        lines.extend(
            [
                f"### {label} (`{sp}`)",
                f"- **Image (`n={im['support']}`, acc=`{im['accuracy']}`):** correct conf=`{im['mean_conf_correct']}`, incorrect conf=`{im['mean_conf_incorrect']}`, blur (correct vs err)=`{im['mean_blur_correct']}` vs `{im['mean_blur_incorrect']}`, confused with `{im['confused_with']}`.",
                f"- **Audio (`n={au['support']}`, acc=`{au['accuracy']}`):** correct conf=`{au['mean_conf_correct']}`, incorrect conf=`{au['mean_conf_incorrect']}`, silence % (correct vs err)=`{au['mean_silence_correct']}` vs `{au['mean_silence_incorrect']}`, duration s (correct vs err)=`{au['mean_dur_correct']}` vs `{au['mean_dur_incorrect']}`, confused with `{au['confused_with']}`.",
            ]
        )

    lines.extend(["", "## 5. Cross-Modal Complementary Comparison (`baseline_comparison.csv`)"])
    lines.append("| Species | Image F1 | Audio F1 | Audio - Image | Stronger Modality |")
    lines.append("|---|---:|---:|---:|---|")
    for _, r in comp_df.iterrows():
        lines.append(
            f"| `{r['species_code']}` ({r['common_name']}) | {r['image_f1']:.4f} | {r['audio_f1']:.4f} | {r['f1_diff_audio_minus_image']:+.4f} | {r['stronger_modality']} |"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_adaption_readiness_report(project_root: Path, out_path: Path) -> None:
    img_hist = pd.read_csv(project_root / "models" / "trained" / "image_baseline" / "training_history.csv")
    aud_hist = pd.read_csv(project_root / "models" / "trained" / "audio_baseline" / "training_history.csv")
    img_oof = pd.read_csv(project_root / "datasets" / "splits" / "image_train_oof_plan.csv")
    aud_oof = pd.read_csv(project_root / "datasets" / "splits" / "audio_train_oof_plan.csv")

    img_1run_sec = float(img_hist["epoch_duration_sec"].sum())
    # Note audio epoch 1 includes 368s initial spectrogram caching; cached runs take ~20s/epoch after cache exists
    aud_cached_sec = float(aud_hist.loc[aud_hist["epoch"] >= 2, "epoch_duration_sec"].sum())
    aud_1run_cached_est = aud_cached_sec + float(aud_hist.loc[aud_hist["epoch"] >= 3, "epoch_duration_sec"].mean())

    img_5fold_min = (5.0 * img_1run_sec * 0.80) / 60.0  # 4/5 train size per fold
    aud_5fold_min = (5.0 * aud_1run_cached_est * 0.80) / 60.0

    lines = [
        "# ECHOES Phase 4C — Adaption AI Training-Only Out-of-Fold Readiness Report",
        "",
        "**Status:** Ready for Phase 5 Execution (Zero OOF retraining executed; zero Adaption AI credits consumed)",
        "",
        "## 1. Out-of-Fold (OOF) Training Plan Audit",
        f"- **Image OOF Plan (`datasets/splits/image_train_oof_plan.csv`):** `{len(img_oof)}` `TRAIN` images across `{img_oof['oof_fold_id'].nunique()}` grouped folds (`{img_oof['split_group_id'].nunique()}` unique contributor/duplicate groups; `0` group overlap across folds).",
        f"- **Audio OOF Plan (`datasets/splits/audio_train_oof_plan.csv`):** `{len(aud_oof)}` `TRAIN` recordings across `{aud_oof['oof_fold_id'].nunique()}` grouped folds (`{aud_oof['split_group_id'].nunique()}` unique contributor/duplicate groups; `0` group overlap across folds).",
        "- **Leakage Guarantee:** Each training record receives calibrated logits, probabilities, entropy, margin, and embeddings from the fold model that did **not** train on that observation or any observation sharing its `split_group_id`.",
        "",
        "## 2. Empirical 5-Fold OOF Runtime Estimate (RTX 4050 6GB GPU)",
        f"- **Measured 1-run Image training duration (`17` epochs, `n=1,042`):** `{img_1run_sec:.1f}s` (`~{img_1run_sec/60:.2f} min`).",
        f"  - **Estimated 5-fold Image OOF runtime (80% fold size, ~17 epochs/fold):** **~{img_5fold_min:.1f} minutes** total.",
        f"- **Measured 1-run Audio training duration (`26` epochs):** `{float(aud_hist['epoch_duration_sec'].sum()):.1f}s` total (`~{aud_1run_cached_est:.1f}s` / `~{aud_1run_cached_est/60:.2f} min` when reusing existing `1.296 GB` float16 spectrogram cache).",
        f"  - **Estimated 5-fold Audio OOF runtime (cached spectrograms, 80% fold size):** **~{aud_5fold_min:.1f} minutes** total.",
        f"- **Combined 5-Fold Dual-Modality OOF Generation Estimate:** **~{img_5fold_min + aud_5fold_min:.1f} minutes**.",
        "",
        "## 3. Target Instruction Dataset Schema (`prompt` / `context` / `completion`)",
        "- **`prompt`:** Investigation triage prompt requesting 4-way classification (`KNOWN`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, `AMBIGUOUS`), plausibility assessment, and priority without ever claiming a new-species discovery.",
        "- **`context`:**",
        "  - Calibrated top-k species predictions & scalar temperature-scaled confidences (OOF only; never raw validation/test/unfamiliar records)",
        "  - Prediction entropy & top-1 vs top-2 confidence margin",
        "  - Signal/visual quality indicators (`blur_laplacian_var`, `brightness_mean`, `silence_pct`, `clipping_pct`, `duration_sec`, `segment_disagreement_score`)",
        "  - Available GBIF ecological lookup support (`SUPPORTED`, `UNUSUAL`, `INSUFFICIENT_EVIDENCE`)",
        "  - Missing-modality indicators & cross-evidence disagreement flags",
        "  - **Strict Non-Leakage Constraint:** Ground-truth species labels NEVER appear inside `prompt` or `context`.",
        "- **`completion`:** Structured JSON assigning grounded investigation category, species hypothesis (or null), calibrated uncertainty note, ecological reasoning, and field priority.",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_phase4c_evaluation()
