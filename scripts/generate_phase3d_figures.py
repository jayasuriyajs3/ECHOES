"""Generate all 11 Phase 3D visualizations using actual measured QA, split, and media data."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.preprocessing.audio_processor import (  # noqa: E402
    AudioPreprocessConfig,
    compute_log_mel_spectrogram,
    load_and_resample_audio,
)
from echoes.preprocessing.image_processor import (  # noqa: E402
    ImagePreprocessConfig,
    load_exif_rgb,
    resize_aspect_preserving,
)


def generate_all_phase3d_figures(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Generate the 11 required Phase 3D charts inside reports/figures/phase3d/."""
    fig_dir = project_root / "reports" / "figures" / "phase3d"
    fig_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = project_root / "datasets" / "splits"
    reports_dir = project_root / "reports"

    aud_qa = pd.read_csv(reports_dir / "audio_quality_assessment.csv", low_memory=False)
    img_qa = pd.read_csv(reports_dir / "image_quality_assessment.csv", low_memory=False)
    dup_df = pd.read_csv(reports_dir / "duplicate_analysis.csv", low_memory=False)
    conf_df = pd.read_csv(reports_dir / "label_conflicts.csv", low_memory=False)
    reg_df = pd.read_csv(project_root / "datasets" / "metadata" / "dataset_registry.csv", low_memory=False)

    aud_train = pd.read_csv(splits_dir / "audio_train.csv", low_memory=False)
    aud_val = pd.read_csv(splits_dir / "audio_validation.csv", low_memory=False)
    aud_test = pd.read_csv(splits_dir / "audio_test.csv", low_memory=False)
    img_train = pd.read_csv(splits_dir / "image_train.csv", low_memory=False)
    img_val = pd.read_csv(splits_dir / "image_validation.csv", low_memory=False)
    img_test = pd.read_csv(splits_dir / "image_test.csv", low_memory=False)
    n_train = pd.read_csv(splits_dir / "noise_train.csv", low_memory=False)
    n_val = pd.read_csv(splits_dir / "noise_validation.csv", low_memory=False)
    n_test = pd.read_csv(splits_dir / "noise_test.csv", low_memory=False)

    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[str] = []

    # 1. Training, validation and testing distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    dist_df = pd.DataFrame(
        {
            "Split": ["TRAIN", "VALIDATION", "TEST"],
            "Audio (Known)": [len(aud_train), len(aud_val), len(aud_test)],
            "Images (Known)": [len(img_train), len(img_val), len(img_test)],
        }
    ).set_index("Split")
    dist_df.plot(kind="bar", ax=ax, color=["#0f766e", "#2563eb"])
    for container in ax.containers:
        ax.bar_label(container, padding=2, fontsize=9)
    ax.set_title("1. Known-Species Training, Validation and Testing Split Sizes")
    ax.set_ylabel("Media Observation Count")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    p1 = fig_dir / "01_train_val_test_distribution.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Species-wise split distribution (Audio + Images side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    aud_sp = pd.DataFrame(
        {
            "TRAIN": aud_train["species_code"].value_counts(),
            "VALIDATION": aud_val["species_code"].value_counts(),
            "TEST": aud_test["species_code"].value_counts(),
        }
    ).fillna(0).sort_index()
    img_sp = pd.DataFrame(
        {
            "TRAIN": img_train["species_code"].value_counts(),
            "VALIDATION": img_val["species_code"].value_counts(),
            "TEST": img_test["species_code"].value_counts(),
        }
    ).fillna(0).sort_index()
    aud_sp.plot(kind="barh", stacked=True, ax=axes[0], color=["#0f766e", "#f59e0b", "#6366f1"])
    axes[0].set_title("Audio Known Species Split Breakdown")
    axes[0].set_xlabel("Recordings")
    img_sp.plot(kind="barh", stacked=True, ax=axes[1], color=["#0f766e", "#f59e0b", "#6366f1"])
    axes[1].set_title("Image Known Species Split Breakdown")
    axes[1].set_xlabel("Images")
    plt.suptitle("2. Species-Wise Group-Stratified Split Distribution", fontsize=13)
    plt.tight_layout()
    p2 = fig_dir / "02_species_wise_split_distribution.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2.name)

    # 3. Audio duration distribution (BirdCLEF capped at 120s view vs Soundscapes noted)
    fig, ax = plt.subplots(figsize=(10, 5))
    bc_dur = aud_qa[aud_qa["dataset_source"] == "BirdCLEF-2024"]["duration_sec"].clip(upper=180)
    esc_dur = aud_qa[aud_qa["dataset_source"] == "ESC-50"]["duration_sec"]
    ss_dur = aud_qa[aud_qa["dataset_source"] == "Zenodo-WG-Soundscapes-16881041"]["duration_sec"]
    ax.hist(bc_dur, bins=36, alpha=0.75, label=f"BirdCLEF-2024 (clipped >180s, n={len(bc_dur)})", color="#0f766e")
    ax.hist(esc_dur, bins=10, alpha=0.7, label=f"ESC-50 (5s clips, n={len(esc_dur)})", color="#f59e0b")
    ax.axvline(5.0, color="#dc2626", linestyle="--", linewidth=1.3, label="5.0s Segment Target")
    ax.set_title(f"3. Audio Duration Distribution (Soundscapes median={ss_dur.median():.0f}s, n={len(ss_dur)})")
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Recording Count")
    ax.legend()
    plt.tight_layout()
    p3 = fig_dir / "03_audio_duration_distribution.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Image resolution distribution
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for src, grp in img_qa.groupby("dataset_source"):
        ax.scatter(grp["width"], grp["height"], alpha=0.55, s=22, label=f"{src} (n={len(grp)})")
    ax.axvline(224, color="#dc2626", linestyle="--", linewidth=1.2, label="224x224 Model Target")
    ax.axhline(224, color="#dc2626", linestyle="--", linewidth=1.2)
    ax.set_title("4. Measured Image Resolution Distribution (Width vs. Height)")
    ax.set_xlabel("Width (pixels)")
    ax.set_ylabel("Height (pixels)")
    ax.legend()
    plt.tight_layout()
    p4 = fig_dir / "04_image_resolution_distribution.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Audio silence percentage
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=aud_qa, x="dataset_source", y="silence_pct", ax=ax, hue="dataset_source", legend=False, palette="Set2")
    ax.axhline(50.0, color="#dc2626", linestyle="--", linewidth=1.2, label="High Silence Flag (50%)")
    ax.set_title("5. Audio Silence Percentage by Source (50ms Frame RMS < 0.002)")
    ax.set_ylabel("Silence (%)")
    ax.set_xlabel("Dataset Source")
    ax.legend()
    plt.tight_layout()
    p5 = fig_dir / "05_audio_silence_percentage.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Image blur distribution (Laplacian variance, log10 scale for readability)
    fig, ax = plt.subplots(figsize=(10, 5))
    img_qa_plot = img_qa.copy()
    img_qa_plot["log10_blur_var"] = np.log10(np.maximum(img_qa_plot["blur_laplacian_var"], 0.1))
    sns.histplot(data=img_qa_plot, x="log10_blur_var", hue="dataset_source", bins=35, kde=True, ax=ax)
    ax.axvline(np.log10(100.0), color="#f59e0b", linestyle="--", linewidth=1.4, label="Blurry Threshold (var=100)")
    ax.axvline(np.log10(30.0), color="#dc2626", linestyle=":", linewidth=1.4, label="Extreme Blur (var=30)")
    ax.set_title("6. Image Blur Score Distribution (log10 Variance of Laplacian at max_dim=512)")
    ax.set_xlabel("log10(Laplacian Variance) — Lower = More Blurry")
    ax.set_ylabel("Image Count")
    ax.legend()
    plt.tight_layout()
    p6 = fig_dir / "06_image_blur_distribution.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    generated.append(p6.name)

    # 7. Duplicate and quarantine statistics
    fig, ax = plt.subplots(figsize=(9.5, 5))
    dq_stats = {
        "Duplicate Pairs Found": int(len(dup_df)),
        "Primary Label Conflicts": int(aud_qa["has_label_conflict"].sum()),
        "Secondary Unfamiliar Quarantine": int((aud_qa["observation_role"] == "QUARANTINED").sum()),
        "Total Split Quarantine": int((reg_df["split_status"] == "QUARANTINE").sum()),
        "Audio Empty/Near-Silent": int(aud_qa["quality_flags"].str.contains("IS_EMPTY_OR_NEAR_SILENT", na=False).sum()),
        "Image Extreme Blur (<30)": int(img_qa["quality_flags"].str.contains("EXTREME_BLUR_LT_30", na=False).sum()),
    }
    bars = ax.barh(list(dq_stats.keys()), list(dq_stats.values()), color="#be123c")
    ax.bar_label(bars, padding=3)
    ax.set_title("7. Duplicate Detection, Label Conflict, Quarantine & Extreme Quality Flags")
    ax.set_xlabel("Observation / Pair Count")
    plt.tight_layout()
    p7 = fig_dir / "07_duplicate_and_quarantine_stats.png"
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    generated.append(p7.name)

    # 8. Training class imbalance
    fig, ax = plt.subplots(figsize=(10.5, 5))
    tr_imb = pd.DataFrame(
        {
            "Audio Train": aud_train["species_code"].value_counts(),
            "Image Train": img_train["species_code"].value_counts(),
        }
    ).fillna(0).sort_values("Audio Train", ascending=False)
    tr_imb.plot(kind="bar", ax=ax, color=["#0d9488", "#3b82f6"])
    ax.set_title("8. Clean Training Split Class Balance Across 10 Known Species")
    ax.set_ylabel("Training Observations")
    ax.set_xlabel("Known Species Code")
    ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    p8 = fig_dir / "08_training_class_imbalance.png"
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    generated.append(p8.name)

    # 9. Noise split distribution (ESC-50 folds & augmentation eligibility)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    noise_all = pd.concat([n_train, n_val, n_test], ignore_index=True)
    noise_ct = pd.crosstab(noise_all["split_status"], noise_all["observation_role"])
    noise_ct = noise_ct.reindex(["NOISE_TRAIN", "NOISE_VALIDATION", "NOISE_TEST"])
    noise_ct.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_title("9. ESC-50 Fold-Preserved Noise Split & Category Breakdown")
    ax.set_ylabel("Recording Count")
    ax.set_xlabel("Split (Folds 1-3 Train, Fold 4 Val, Fold 5 Test)")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    p9 = fig_dir / "09_noise_split_distribution.png"
    fig.savefig(p9, dpi=160)
    plt.close(fig)
    generated.append(p9.name)

    # 10. Sample training waveforms and log-mel spectrograms (4 distinct known training species)
    cfg_aud = AudioPreprocessConfig()
    sample_auds = aud_train.groupby("species_code").first().reset_index().head(4)
    fig, axes = plt.subplots(len(sample_auds), 2, figsize=(12, 2.8 * len(sample_auds)))
    for i, r in enumerate(sample_auds.itertuples()):
        wave, sr = load_and_resample_audio(project_root / str(r.local_path), cfg_aud.sample_rate_hz)
        clip = wave[: int(cfg_aud.segment_duration_sec * sr)]
        if clip.size < int(cfg_aud.segment_duration_sec * sr):
            clip = np.pad(clip, (0, int(cfg_aud.segment_duration_sec * sr) - clip.size))
        t_axis = np.linspace(0, cfg_aud.segment_duration_sec, clip.size)
        axes[i, 0].plot(t_axis, clip, linewidth=0.6, color="#0f766e")
        axes[i, 0].set_title(f"{r.species_code} ({r.source_identifier}) — Waveform (TRAIN)")
        axes[i, 0].set_ylabel("Amp")
        lm = compute_log_mel_spectrogram(clip, cfg_aud)
        axes[i, 1].imshow(lm, aspect="auto", origin="lower", cmap="magma")
        axes[i, 1].set_title(f"{r.species_code} — 128-Mel Log Spectrogram (32kHz, 5s)")
        axes[i, 1].set_ylabel("Mel Bin")
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frame")
    plt.suptitle("10. Sample Training Waveforms and Log-Mel Spectrograms", fontsize=13)
    plt.tight_layout()
    p10 = fig_dir / "10_sample_training_spectrograms.png"
    fig.savefig(p10, dpi=150)
    plt.close(fig)
    generated.append(p10.name)

    # 11. Original vs preprocessed image comparisons (4 training images)
    cfg_img = ImagePreprocessConfig()
    sample_imgs = img_train.groupby("species_code").first().reset_index().head(4)
    fig, axes = plt.subplots(len(sample_imgs), 2, figsize=(8.5, 3.0 * len(sample_imgs)))
    for i, r in enumerate(sample_imgs.itertuples()):
        orig = load_exif_rgb(project_root / str(r.local_path))
        prep = resize_aspect_preserving(orig, (cfg_img.target_width, cfg_img.target_height), mode=cfg_img.resize_mode)
        axes[i, 0].imshow(orig)
        axes[i, 0].set_title(f"{r.species_code} Original ({orig.size[0]}x{orig.size[1]})")
        axes[i, 0].axis("off")
        axes[i, 1].imshow(prep)
        axes[i, 1].set_title(f"Preprocessed Letterbox (224x224)")
        axes[i, 1].axis("off")
    plt.suptitle("11. Training Images: Original vs. Aspect-Preserving 224x224", fontsize=13)
    plt.tight_layout()
    p11 = fig_dir / "11_image_preprocessing_comparisons.png"
    fig.savefig(p11, dpi=150)
    plt.close(fig)
    generated.append(p11.name)

    manifest = {"generated_figures": generated, "output_dir": str(fig_dir)}
    (fig_dir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} Phase 3D figures in {fig_dir}")
    return manifest


if __name__ == "__main__":
    generate_all_phase3d_figures()
