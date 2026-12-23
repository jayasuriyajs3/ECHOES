"""Generate all 12 Phase 4B audio training, calibration, PCA, and segment timeline charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.audio.dataset import _fix_time_frames, load_audio_normalization_stats  # noqa: E402
from echoes.preprocessing.audio_processor import (  # noqa: E402
    build_mel_filterbank,
    compute_log_mel_spectrogram,
    load_and_resample_audio,
    segment_waveform,
)


def generate_all_phase4b_figures(project_root: Path = PROJECT_ROOT) -> dict:
    model_dir = project_root / "models" / "trained" / "audio_baseline"
    reports_dir = project_root / "reports"
    emb_dir = project_root / "datasets" / "processed" / "embeddings"
    fig_dir = reports_dir / "figures" / "phase4b"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hist_df = pd.read_csv(model_dir / "training_history.csv")
    metrics = json.loads((model_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    preds_df = pd.read_csv(reports_dir / "audio_validation_predictions.csv", low_memory=False)
    seg_preds_df = pd.read_csv(reports_dir / "audio_validation_segments_predictions.csv", low_memory=False)
    rep_df = pd.read_csv(reports_dir / "audio_classification_report.csv")
    pca_df = pd.read_csv(emb_dir / "audio_train_pca_2d.csv")
    emb_meta = json.loads((emb_dir / "audio_embedding_metadata.json").read_text(encoding="utf-8"))

    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[str] = []
    stage_switch = hist_df.loc[hist_df["stage"] == 2, "epoch"].min()

    # 1. Train vs Val Accuracy
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist_df["epoch"], hist_df["train_acc"], marker="o", label="Train Recording Acc", color="#0f766e")
    ax.plot(hist_df["epoch"], hist_df["val_acc"], marker="s", label="Validation Recording Acc", color="#2563eb")
    if pd.notna(stage_switch):
        ax.axvline(float(stage_switch) - 0.5, color="#dc2626", linestyle="--", label="Stage 2 Unfreeze")
    ax.axvline(metrics["best_epoch"], color="#16a34a", linestyle=":", label=f"Best Epoch ({metrics['best_epoch']})")
    ax.set_title("1. Audio EfficientNet-B0 MIL Recording-Level Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    p1 = fig_dir / "01_train_vs_val_accuracy.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Train vs Val Loss
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist_df["epoch"], hist_df["train_loss"], marker="o", label="Train Loss (Class-Weighted)", color="#d97706")
    ax.plot(hist_df["epoch"], hist_df["val_loss"], marker="s", label="Validation Loss", color="#7c3aed")
    if pd.notna(stage_switch):
        ax.axvline(float(stage_switch) - 0.5, color="#dc2626", linestyle="--", label="Stage 2 Unfreeze")
    ax.set_title("2. Audio EfficientNet-B0 MIL Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    plt.tight_layout()
    p2 = fig_dir / "02_train_vs_val_loss.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Validation Macro F1
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist_df["epoch"], hist_df["val_macro_f1"], marker="D", color="#16a34a", label="Validation Macro F1")
    ax.axvline(metrics["best_epoch"], color="#0f172a", linestyle=":", label=f"Best ({metrics['macro_f1']:.4f} @ ep {metrics['best_epoch']})")
    ax.set_title("3. Audio Validation Recording-Level Macro F1 Trajectory")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    p3 = fig_dir / "03_validation_macro_f1.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4 & 5. Raw & Normalized Confusion Matrices
    class_names = metrics["class_names"]
    cm = np.array(metrics["confusion_matrix"])
    cm_norm = np.array(metrics["normalized_confusion_matrix"])

    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("4. Audio Recording-Level Validation Confusion Matrix")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("True Species")
    plt.tight_layout()
    p4 = fig_dir / "04_confusion_matrix.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated.append(p4.name)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlGnBu", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title("5. Normalized Audio Validation Confusion Matrix")
    ax.set_xlabel("Predicted Species")
    ax.set_ylabel("True Species")
    plt.tight_layout()
    p5 = fig_dir / "05_normalized_confusion_matrix.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Per-Species Performance
    fig, ax = plt.subplots(figsize=(11, 5.5))
    rep_df.set_index("species_code")[["precision", "recall", "f1_score"]].plot(kind="bar", ax=ax, color=["#0ea5e9", "#f59e0b", "#10b981"])
    ax.set_title("6. Per-Species Audio Validation Precision, Recall & F1")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    p6 = fig_dir / "06_per_species_performance.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    generated.append(p6.name)

    # 7. Confidence Distribution
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ok_conf = preds_df[preds_df["correct"]]["confidence"]
    err_conf = preds_df[~preds_df["correct"]]["confidence"]
    ax.hist(ok_conf, bins=16, range=(0, 1), alpha=0.7, label=f"Correct (n={len(ok_conf)})", color="#16a34a")
    if len(err_conf) > 0:
        ax.hist(err_conf, bins=16, range=(0, 1), alpha=0.75, label=f"Incorrect (n={len(err_conf)})", color="#dc2626")
    ax.set_title("7. Audio Validation Recording Confidence Distribution")
    ax.set_xlabel("Predicted Softmax Confidence")
    ax.set_ylabel("Recording Count")
    ax.legend()
    plt.tight_layout()
    p7 = fig_dir / "07_confidence_distribution.png"
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    generated.append(p7.name)

    # 8. Calibration Reliability Diagram
    bins = [b for b in metrics["ece_bins"] if b["count"] > 0]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    if bins:
        xs = [b["avg_confidence"] for b in bins]
        ys = [b["avg_accuracy"] for b in bins]
        ax.plot(xs, ys, marker="o", linewidth=2, color="#2563eb", label=f"Model (ECE={metrics['expected_calibration_error']:.4f})")
        for b in bins:
            ax.annotate(f"n={b['count']}", (b["avg_confidence"], b["avg_accuracy"]), textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax.set_title("8. Audio Validation Calibration Reliability Diagram")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend()
    plt.tight_layout()
    p8 = fig_dir / "08_calibration_reliability_diagram.png"
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    generated.append(p8.name)

    # 9 & 10. Correct and Incorrect Spectrogram Examples
    _, _, prep_cfg = load_audio_normalization_stats(project_root / "datasets" / "processed" / "audio_normalization_stats.json")
    mel_fb = build_mel_filterbank(prep_cfg.sample_rate_hz, prep_cfg.n_fft, prep_cfg.n_mels, prep_cfg.fmin_hz, prep_cfg.fmax_hz)

    def _save_spec_grid(sub_df: pd.DataFrame, title: str, out_path: Path) -> None:
        n = min(4, len(sub_df))
        if n == 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "No samples in this category.", ha="center", va="center")
            ax.axis("off")
            ax.set_title(title)
            fig.savefig(out_path, dpi=140)
            plt.close(fig)
            return
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        axes_flat = axes.ravel()
        for i in range(4):
            ax = axes_flat[i]
            if i >= n:
                ax.axis("off")
                continue
            r = sub_df.iloc[i]
            wave, _ = load_and_resample_audio(project_root / str(r["local_path"]), prep_cfg.sample_rate_hz)
            segs = segment_waveform(wave, prep_cfg)
            best_seg = max(segs, key=lambda x: x["segment_rms"])
            lm = _fix_time_frames(compute_log_mel_spectrogram(best_seg["waveform"], prep_cfg, mel_fb=mel_fb), 501)
            ax.imshow(lm, aspect="auto", origin="lower", cmap="magma")
            ax.set_title(
                f"True: {r['ground_truth_species']} | Pred: {r['predicted_species']}\n"
                f"Conf={r['confidence']:.3f} | Dur={r['duration_sec']:.1f}s",
                fontsize=9,
            )
            ax.set_ylabel("Mel Bin")
            ax.set_xlabel("Frame")
        plt.suptitle(title, fontsize=12)
        plt.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    ok_specs = preds_df[preds_df["correct"]].sort_values("confidence", ascending=False).groupby("ground_truth_species").first().reset_index().head(4)
    p9 = fig_dir / "09_correctly_classified_spectrograms.png"
    _save_spec_grid(ok_specs, "9. Sample Correctly Classified Validation Spectrograms", p9)
    generated.append(p9.name)

    err_specs = preds_df[~preds_df["correct"]].sort_values("confidence", ascending=False).head(4)
    p10 = fig_dir / "10_incorrectly_classified_spectrograms.png"
    _save_spec_grid(err_specs, "10. Sample Incorrectly Classified Validation Spectrograms", p10)
    generated.append(p10.name)

    # 11. Audio Embedding 2D PCA (fit strictly on audio_train)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="species_code", style="species_code", s=45, alpha=0.8, ax=ax)
    evr = emb_meta["pca_explained_variance_ratio"]
    ax.set_title(f"11. Audio EfficientNet-B0 Training Embeddings PCA (n={len(pca_df)}, TRAIN-only Fit)")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Known Species")
    plt.tight_layout()
    p11 = fig_dir / "11_audio_embedding_pca.png"
    fig.savefig(p11, dpi=160)
    plt.close(fig)
    generated.append(p11.name)

    # 12. Segment-level prediction timeline on a multi-segment validation recording
    multi_rec = preds_df[preds_df["segments_evaluated"] >= 6].sort_values("segments_evaluated", ascending=False)
    sample_oid = multi_rec.iloc[0]["observation_id"] if not multi_rec.empty else seg_preds_df.iloc[0]["parent_observation_id"]
    sub_tl = seg_preds_df[seg_preds_df["parent_observation_id"] == sample_oid].sort_values("start_time_sec")
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(sub_tl["start_time_sec"], sub_tl["segment_true_species_prob"], marker="o", label="True Species Prob per 5s Window", color="#0f766e")
    ax.plot(sub_tl["start_time_sec"], sub_tl["segment_top_prob"], marker="x", linestyle="--", label="Top-1 Segment Prob", color="#f59e0b")
    for _, sr in sub_tl.iterrows():
        ax.annotate(sr["segment_predicted_species"], (sr["start_time_sec"], sr["segment_top_prob"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_title(f"12. Segment-Level Prediction Timeline ({sample_oid}, true={sub_tl.iloc[0]['parent_ground_truth_species']}, rec_pred={sub_tl.iloc[0]['parent_predicted_species']})")
    ax.set_xlabel("Segment Start Time (s)")
    ax.set_ylabel("Segment Softmax Probability")
    ax.set_ylim(-0.05, 1.12)
    ax.legend()
    plt.tight_layout()
    p12 = fig_dir / "12_segment_prediction_timeline.png"
    fig.savefig(p12, dpi=160)
    plt.close(fig)
    generated.append(p12.name)

    manifest = {"generated_figures": generated, "output_dir": str(fig_dir)}
    (fig_dir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} Phase 4B figures in {fig_dir}")
    return manifest


if __name__ == "__main__":
    generate_all_phase4b_figures()
