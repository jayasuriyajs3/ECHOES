"""Generate all 11 Phase 4A training, validation, calibration, and embedding charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_all_phase4a_figures(project_root: Path = PROJECT_ROOT) -> dict:
    model_dir = project_root / "models" / "trained" / "image_baseline"
    reports_dir = project_root / "reports"
    emb_dir = project_root / "datasets" / "processed" / "embeddings"
    fig_dir = reports_dir / "figures" / "phase4a"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hist_df = pd.read_csv(model_dir / "training_history.csv")
    metrics = json.loads((model_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    preds_df = pd.read_csv(reports_dir / "image_validation_predictions.csv", low_memory=False)
    rep_df = pd.read_csv(reports_dir / "image_classification_report.csv")
    pca_df = pd.read_csv(emb_dir / "image_train_pca_2d.csv")
    emb_meta = json.loads((emb_dir / "image_embedding_metadata.json").read_text(encoding="utf-8"))

    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[str] = []
    stage_switch = hist_df.loc[hist_df["stage"] == 2, "epoch"].min()

    # 1. Training vs validation accuracy
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist_df["epoch"], hist_df["train_acc"], marker="o", label="Train Accuracy", color="#0f766e")
    ax.plot(hist_df["epoch"], hist_df["val_acc"], marker="s", label="Validation Accuracy", color="#2563eb")
    if pd.notna(stage_switch):
        ax.axvline(float(stage_switch) - 0.5, color="#dc2626", linestyle="--", label="Stage 2 Unfreeze")
    ax.axvline(metrics["best_epoch"], color="#16a34a", linestyle=":", label=f"Best Epoch ({metrics['best_epoch']})")
    ax.set_title("1. EfficientNet-B0 Training vs. Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    p1 = fig_dir / "01_train_vs_val_accuracy.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Training vs validation loss
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss", color="#d97706")
    ax.plot(hist_df["epoch"], hist_df["val_loss"], marker="s", label="Validation Loss", color="#7c3aed")
    if pd.notna(stage_switch):
        ax.axvline(float(stage_switch) - 0.5, color="#dc2626", linestyle="--", label="Stage 2 Unfreeze")
    ax.set_title("2. EfficientNet-B0 Training vs. Validation Cross-Entropy Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    plt.tight_layout()
    p2 = fig_dir / "02_train_vs_val_loss.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Validation Macro F1 trajectory
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist_df["epoch"], hist_df["val_macro_f1"], marker="D", color="#16a34a", label="Validation Macro F1")
    ax.axvline(metrics["best_epoch"], color="#0f172a", linestyle=":", label=f"Best ({metrics['macro_f1']:.4f} @ ep {metrics['best_epoch']})")
    ax.set_title("3. Validation Macro F1 Score Across Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    p3 = fig_dir / "03_validation_macro_f1.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4 & 5. Raw & Normalized confusion matrices
    class_names = metrics["class_names"]
    cm = np.array(metrics["confusion_matrix"])
    cm_norm = np.array(metrics["normalized_confusion_matrix"])

    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("4. Validation Confusion Matrix (Counts)")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("True Species")
    plt.tight_layout()
    p4 = fig_dir / "04_confusion_matrix.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated.append(p4.name)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGnBu", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("5. Normalized Validation Confusion Matrix (Recall per Row)")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("True Species")
    plt.tight_layout()
    p5 = fig_dir / "05_normalized_confusion_matrix.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Per-species Precision, Recall, F1
    fig, ax = plt.subplots(figsize=(11, 5.5))
    rep_plot = rep_df.set_index("species_code")[["precision", "recall", "f1_score"]]
    rep_plot.plot(kind="bar", ax=ax, color=["#0ea5e9", "#f59e0b", "#10b981"])
    ax.set_title("6. Per-Species Validation Precision, Recall & F1")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    p6 = fig_dir / "06_per_species_performance.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    generated.append(p6.name)

    # 7. Confidence distribution (Correct vs Incorrect)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ok_conf = preds_df[preds_df["correct"]]["confidence"]
    err_conf = preds_df[~preds_df["correct"]]["confidence"]
    ax.hist(ok_conf, bins=16, range=(0, 1), alpha=0.7, label=f"Correct (n={len(ok_conf)})", color="#16a34a")
    if len(err_conf) > 0:
        ax.hist(err_conf, bins=16, range=(0, 1), alpha=0.75, label=f"Incorrect (n={len(err_conf)})", color="#dc2626")
    ax.set_title("7. Validation Top-1 Confidence Distribution (Correct vs. Incorrect)")
    ax.set_xlabel("Predicted Softmax Confidence")
    ax.set_ylabel("Observation Count")
    ax.legend()
    plt.tight_layout()
    p7 = fig_dir / "07_confidence_distribution.png"
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    generated.append(p7.name)

    # 8. Calibration reliability diagram
    bins = [b for b in metrics["ece_bins"] if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    if bins:
        xs = [b["avg_confidence"] for b in bins]
        ys = [b["avg_accuracy"] for b in bins]
        ax.plot(xs, ys, marker="o", linewidth=2, color="#2563eb", label=f"Model (ECE={metrics['expected_calibration_error']:.4f})")
        for b in bins:
            ax.annotate(f"n={b['count']}", (b["avg_confidence"], b["avg_accuracy"]), textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax.set_title("8. Validation Calibration Reliability Diagram (10 Bins)")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Validation Accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend()
    plt.tight_layout()
    p8 = fig_dir / "08_calibration_reliability_diagram.png"
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    generated.append(p8.name)

    # Helper for sample prediction grids
    def _save_prediction_grid(sub_df: pd.DataFrame, title: str, out_path: Path) -> None:
        n = min(6, len(sub_df))
        if n == 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "No samples in this category.", ha="center", va="center")
            ax.axis("off")
            ax.set_title(title)
            fig.savefig(out_path, dpi=140)
            plt.close(fig)
            return
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(11, 3.8 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for idx in range(len(axes_flat)):
            ax = axes_flat[idx]
            if idx >= n:
                ax.axis("off")
                continue
            r = sub_df.iloc[idx]
            with Image.open(project_root / str(r["local_path"])) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                ax.imshow(rgb)
            ax.set_title(
                f"True: {r['ground_truth_species']} | Pred: {r['predicted_species']}\n"
                f"Conf={r['confidence']:.3f} | Blur={r['blur_laplacian_var']:.0f}",
                fontsize=9,
            )
            ax.axis("off")
        plt.suptitle(title, fontsize=12)
        plt.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    # 9. Sample correct predictions
    ok_samples = preds_df[preds_df["correct"]].sort_values("confidence", ascending=False).groupby("ground_truth_species").first().reset_index().head(6)
    p9 = fig_dir / "09_sample_correct_predictions.png"
    _save_prediction_grid(ok_samples, "9. Sample Correct Validation Predictions", p9)
    generated.append(p9.name)

    # 10. Sample incorrect predictions
    err_samples = preds_df[~preds_df["correct"]].sort_values("confidence", ascending=False).head(6)
    p10 = fig_dir / "10_sample_incorrect_predictions.png"
    _save_prediction_grid(err_samples, "10. Sample Incorrect Validation Predictions (Highest Confidence Errors)", p10)
    generated.append(p10.name)

    # 11. Training embedding 2D PCA (fit on image_train ONLY)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="species_code", style="species_code", s=45, alpha=0.8, ax=ax)
    evr = emb_meta["pca_explained_variance_ratio"]
    ax.set_title(f"11. EfficientNet-B0 Training Embeddings PCA (n={len(pca_df)}, TRAIN-only Fit)")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Known Species")
    plt.tight_layout()
    p11 = fig_dir / "11_training_embedding_pca.png"
    fig.savefig(p11, dpi=160)
    plt.close(fig)
    generated.append(p11.name)

    manifest = {"generated_figures": generated, "output_dir": str(fig_dir)}
    (fig_dir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} Phase 4A figures in {fig_dir}")
    return manifest


if __name__ == "__main__":
    generate_all_phase4a_figures()
