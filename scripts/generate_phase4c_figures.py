"""Generate all 8 Phase 4C calibration, selective risk, error, and cross-modal figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_all_phase4c_figures(project_root: Path = PROJECT_ROOT) -> dict:
    reports_dir = project_root / "reports"
    cal_dir = project_root / "models" / "calibrated"
    fig_dir = reports_dir / "figures" / "phase4c"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cal_metrics = json.loads((reports_dir / "calibration_metrics.json").read_text(encoding="utf-8"))
    sel_df = pd.read_csv(reports_dir / "selective_prediction_analysis.csv")
    comp_df = pd.read_csv(reports_dir / "baseline_comparison.csv")
    img_preds = pd.read_csv(reports_dir / "image_validation_predictions.csv", low_memory=False)
    aud_preds = pd.read_csv(reports_dir / "audio_validation_predictions.csv", low_memory=False)

    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[str] = []

    def _plot_reliability(cal_key: str, title: str, out_path: Path) -> None:
        c = cal_metrics[cal_key]
        u_bins = [b for b in c["uncalibrated"]["ece_bins"] if b["count"] > 0]
        o_bins = [b for b in c["cross_fitted_calibrated"]["ece_bins"] if b["count"] > 0]
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        ax.plot(
            [b["avg_confidence"] for b in u_bins],
            [b["avg_accuracy"] for b in u_bins],
            marker="o",
            color="#dc2626",
            linewidth=2,
            label=f"Uncalibrated (ECE={c['uncalibrated']['ece']:.4f})",
        )
        ax.plot(
            [b["avg_confidence"] for b in o_bins],
            [b["avg_accuracy"] for b in o_bins],
            marker="s",
            color="#0f766e",
            linewidth=2,
            label=f"OOF Calibrated T={c['cross_fitted_mean_temperature']:.3f} (ECE={c['cross_fitted_calibrated']['ece']:.4f})",
        )
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Validation Accuracy")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend()
        plt.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)

    # 1. Image reliability diagram before & after
    p1 = fig_dir / "01_image_reliability_before_after.png"
    _plot_reliability("image", "1. Image Model Reliability Diagram (Before vs. OOF Temperature Scaling)", p1)
    generated.append(p1.name)

    # 2. Audio reliability diagram before & after
    p2 = fig_dir / "02_audio_reliability_before_after.png"
    _plot_reliability("audio", "2. Audio MIL Model Reliability Diagram (Before vs. OOF Temperature Scaling)", p2)
    generated.append(p2.name)

    # 3. Confidence vs Accepted Accuracy across thresholds
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for (mod, st), color, ls in (
        (("image", "uncalibrated"), "#3b82f6", "--"),
        (("image", "cross_fitted_calibrated"), "#1d4ed8", "-"),
        (("audio", "uncalibrated"), "#f59e0b", "--"),
        (("audio", "cross_fitted_calibrated"), "#b45309", "-"),
    ):
        sub = sel_df[(sel_df["modality"] == mod) & (sel_df["calibration_state"] == st)]
        ax.plot(sub["threshold"], sub["accepted_accuracy"], marker="o", linestyle=ls, color=color, label=f"{mod} ({st})")
    ax.set_title("3. Confidence Threshold vs. Accepted Accuracy")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Accepted Accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.legend()
    plt.tight_layout()
    p3 = fig_dir / "03_confidence_vs_accuracy.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Risk vs Coverage curves
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for (mod, st), color, ls in (
        (("image", "uncalibrated"), "#3b82f6", "--"),
        (("image", "cross_fitted_calibrated"), "#1d4ed8", "-"),
        (("audio", "uncalibrated"), "#f59e0b", "--"),
        (("audio", "cross_fitted_calibrated"), "#b45309", "-"),
    ):
        sub = sel_df[(sel_df["modality"] == mod) & (sel_df["calibration_state"] == st)]
        ax.plot(sub["coverage"], sub["selective_risk"], marker="s", linestyle=ls, color=color, label=f"{mod} ({st})")
    ax.set_title("4. Selective Risk vs. Coverage Curves (Thresholds 0.40 - 0.95)")
    ax.set_xlabel("Coverage (Fraction Accepted)")
    ax.set_ylabel("Selective Risk (Error Rate Among Accepted)")
    ax.legend()
    plt.tight_layout()
    p4 = fig_dir / "04_risk_vs_coverage.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Species-wise Image vs Audio F1 comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    cplot = comp_df.set_index("species_code")[["image_f1", "audio_f1"]]
    cplot.plot(kind="bar", ax=ax, color=["#2563eb", "#0f766e"])
    ax.set_title("5. Species-Wise Baseline F1 Comparison: Image vs. Audio (Validation Only)")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=35)
    ax.legend(["Image Baseline F1", "Audio MIL Baseline F1"])
    plt.tight_layout()
    p5 = fig_dir / "05_species_image_vs_audio_f1.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Incorrect high-confidence prediction distribution (uncalibrated vs calibrated)
    img_probs_u = np.load(cal_dir / "image_val_probs_uncalibrated.npy")
    img_probs_o = np.load(cal_dir / "image_val_probs_oof_calibrated.npy")
    aud_probs_u = np.load(cal_dir / "audio_val_probs_uncalibrated.npy")
    aud_probs_o = np.load(cal_dir / "audio_val_probs_oof_calibrated.npy")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    img_err_mask = ~img_preds["correct"].to_numpy(dtype=bool)
    aud_err_mask = ~aud_preds["correct"].to_numpy(dtype=bool)
    axes[0].hist(img_probs_u.max(axis=1)[img_err_mask], bins=10, range=(0, 1), alpha=0.6, label="Uncalibrated", color="#dc2626")
    axes[0].hist(img_probs_o.max(axis=1)[img_err_mask], bins=10, range=(0, 1), alpha=0.6, label="OOF Calibrated", color="#0f766e")
    axes[0].axvline(0.70, color="#1e293b", linestyle="--", label="High-Conf (0.70)")
    axes[0].set_title(f"Image Incorrect Confidence (n={img_err_mask.sum()})")
    axes[0].set_xlabel("Confidence on Errors")
    axes[0].legend()

    axes[1].hist(aud_probs_u.max(axis=1)[aud_err_mask], bins=10, range=(0, 1), alpha=0.6, label="Uncalibrated", color="#dc2626")
    axes[1].hist(aud_probs_o.max(axis=1)[aud_err_mask], bins=10, range=(0, 1), alpha=0.6, label="OOF Calibrated", color="#0f766e")
    axes[1].axvline(0.70, color="#1e293b", linestyle="--", label="High-Conf (0.70)")
    axes[1].set_title(f"Audio Incorrect Confidence (n={aud_err_mask.sum()})")
    axes[1].set_xlabel("Confidence on Errors")
    axes[1].legend()
    plt.suptitle("6. Incorrect Prediction Confidence Shift After Temperature Scaling", fontsize=13)
    plt.tight_layout()
    p6 = fig_dir / "06_incorrect_high_confidence_distribution.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    generated.append(p6.name)

    # 7. Prediction entropy distribution (Correct vs Incorrect)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(data=img_preds, x="prediction_entropy", hue="correct", bins=20, ax=axes[0], palette={True: "#16a34a", False: "#dc2626"})
    axes[0].set_title("Image Validation Prediction Entropy")
    sns.histplot(data=aud_preds, x="prediction_entropy", hue="correct", bins=20, ax=axes[1], palette={True: "#16a34a", False: "#dc2626"})
    axes[1].set_title("Audio Validation Prediction Entropy")
    plt.suptitle("7. Prediction Entropy Separation (Correct vs. Incorrect)", fontsize=13)
    plt.tight_layout()
    p7 = fig_dir / "07_prediction_entropy_distribution.png"
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    generated.append(p7.name)

    # 8. Overall Model Performance & Calibration Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    iu, io = cal_metrics["image"]["uncalibrated"], cal_metrics["image"]["cross_fitted_calibrated"]
    au, ao = cal_metrics["audio"]["uncalibrated"], cal_metrics["audio"]["cross_fitted_calibrated"]
    perf_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Macro F1", "Brier Score", "NLL", "ECE"],
            "Image (Uncal)": [iu["accuracy"], iu["macro_f1"], iu["brier_score"], iu["nll"], iu["ece"]],
            "Image (OOF Cal)": [io["accuracy"], io["macro_f1"], io["brier_score"], io["nll"], io["ece"]],
            "Audio (Uncal)": [au["accuracy"], au["macro_f1"], au["brier_score"], au["nll"], au["ece"]],
            "Audio (OOF Cal)": [ao["accuracy"], ao["macro_f1"], ao["brier_score"], ao["nll"], ao["ece"]],
        }
    ).set_index("Metric")
    perf_df.loc[["Accuracy", "Macro F1"]].plot(kind="bar", ax=axes[0], colormap="Paired")
    axes[0].set_title("Closed-Set Accuracy & Macro F1")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=0)
    perf_df.loc[["Brier Score", "NLL", "ECE"]].plot(kind="bar", ax=axes[1], colormap="Paired")
    axes[1].set_title("Probabilistic Calibration Metrics (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=0)
    plt.suptitle("8. Image vs. Audio Baseline Performance & Calibration Comparison", fontsize=13)
    plt.tight_layout()
    p8 = fig_dir / "08_model_performance_comparison.png"
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    generated.append(p8.name)

    manifest = {"generated_figures": generated, "output_dir": str(fig_dir)}
    (fig_dir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} Phase 4C figures in {fig_dir}")
    return manifest


if __name__ == "__main__":
    generate_all_phase4c_figures()
