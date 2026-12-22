"""Generate Phase 3A acquisition summary JSON, Markdown report, failure/quarantine CSVs, and charts."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_phase3a_outputs(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    meta_dir = project_root / "datasets" / "metadata"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures" / "phase3a"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    audio_manifest_df = pd.read_csv(meta_dir / "audio_download_manifest.csv", low_memory=False)
    audio_status_df = (
        pd.read_csv(meta_dir / "audio_download_status.csv", low_memory=False)
        if (meta_dir / "audio_download_status.csv").is_file()
        else pd.DataFrame()
    )
    image_manifest_df = (
        pd.read_csv(meta_dir / "image_download_manifest.csv", low_memory=False)
        if (meta_dir / "image_download_manifest.csv").is_file()
        else pd.DataFrame()
    )
    registry_df = (
        pd.read_csv(meta_dir / "dataset_registry.csv", low_memory=False)
        if (meta_dir / "dataset_registry.csv").is_file()
        else pd.DataFrame()
    )

    # Export quarantined observations
    quarantined_df = audio_manifest_df[audio_manifest_df["quarantine_status"] == "QUARANTINED"].copy()
    quarantined_csv = reports_dir / "quarantined_observations.csv"
    quarantined_df.to_csv(quarantined_csv, index=False, encoding="utf-8")

    # Export failed downloads (combining audio failures + image download failures if any)
    failed_frames: list[pd.DataFrame] = []
    if not audio_status_df.empty:
        aud_fail = audio_status_df[audio_status_df["validation_status"] != "VALID"].copy()
        if not aud_fail.empty:
            failed_frames.append(
                pd.DataFrame(
                    {
                        "modality": "audio",
                        "species_code": aud_fail["primary_label"],
                        "source_identifier": aud_fail["source_identifier"],
                        "url": aud_fail["recording_url"],
                        "status": aud_fail["validation_status"],
                        "error": aud_fail["error_message"],
                    }
                )
            )
    img_fail_path = reports_dir / "failed_image_downloads.csv"
    if img_fail_path.is_file():
        img_fail = pd.read_csv(img_fail_path, low_memory=False)
        if not img_fail.empty:
            img_fail["status"] = "FAILED"
            failed_frames.append(
                img_fail[["modality", "species_code", "source_identifier", "url", "status", "error"]]
            )

    failed_all_df = (
        pd.concat(failed_frames, ignore_index=True)
        if failed_frames
        else pd.DataFrame(columns=["modality", "species_code", "source_identifier", "url", "status", "error"])
    )
    failed_csv = reports_dir / "failed_downloads.csv"
    failed_all_df.to_csv(failed_csv, index=False, encoding="utf-8")

    # Compute summary metrics from actual downloaded files
    aud_valid = audio_status_df[audio_status_df["validation_status"] == "VALID"] if not audio_status_df.empty else pd.DataFrame()
    img_valid = image_manifest_df[image_manifest_df["validation_status"] == "VALID"] if not image_manifest_df.empty else pd.DataFrame()

    total_audio_duration_sec = float(aud_valid["duration_sec"].fillna(0).sum()) if not aud_valid.empty else 0.0
    total_audio_bytes = int(aud_valid["file_size_bytes"].fillna(0).sum()) if not aud_valid.empty else 0
    total_image_bytes = int(img_valid["file_size_bytes"].fillna(0).sum()) if not img_valid.empty else 0
    total_bytes = total_audio_bytes + total_image_bytes

    audio_sha_dups = int(aud_valid["sha256"].dropna().duplicated().sum()) if not aud_valid.empty else 0
    image_sha_dups = int(img_valid["sha256"].dropna().duplicated().sum()) if not img_valid.empty else 0
    audio_corrupt = int((audio_status_df["validation_status"] == "CORRUPT").sum()) if not audio_status_df.empty else 0

    # Per-species breakdown
    species_rows: list[dict[str, Any]] = []
    all_species = sorted(audio_manifest_df["primary_label"].unique().tolist())
    for sp in all_species:
        m_sub = audio_manifest_df[audio_manifest_df["primary_label"] == sp]
        role = str(m_sub["observation_role"].iloc[0])
        common = str(m_sub["common_name"].iloc[0])
        a_sub = aud_valid[aud_valid["primary_label"] == sp] if not aud_valid.empty else pd.DataFrame()
        i_sub = img_valid[img_valid["species_code"] == sp] if not img_valid.empty else pd.DataFrame()
        q_cnt = int((m_sub["quarantine_status"] == "QUARANTINED").sum())
        species_rows.append(
            {
                "species_code": sp,
                "common_name": common,
                "role": role,
                "audio_manifest_target": int(len(m_sub)),
                "audio_downloaded_valid": int(len(a_sub)),
                "audio_quarantined_in_manifest": q_cnt,
                "audio_duration_hours": round(float(a_sub["duration_sec"].fillna(0).sum()) / 3600.0, 3) if not a_sub.empty else 0.0,
                "audio_mb": round(float(a_sub["file_size_bytes"].fillna(0).sum()) / (1024**2), 2) if not a_sub.empty else 0.0,
                "image_target": 150 if role == "KNOWN" else 50,
                "images_downloaded_valid": int(len(i_sub)),
                "images_mb": round(float(i_sub["file_size_bytes"].fillna(0).sum()) / (1024**2), 2) if not i_sub.empty else 0.0,
            }
        )
    sp_summary_df = pd.DataFrame(species_rows)

    audio_valid_cnt = int(len(aud_valid))
    audio_failed_cnt = int((audio_status_df["validation_status"] != "VALID").sum()) if not audio_status_df.empty else 0
    audio_pending_cnt = max(0, int(len(audio_manifest_df)) - audio_valid_cnt - audio_failed_cnt)

    summary = {
        "audio_manifest_total": int(len(audio_manifest_df)),
        "audio_downloaded_valid": audio_valid_cnt,
        "audio_failed_or_corrupt": audio_failed_cnt,
        "audio_pending_unattempted": audio_pending_cnt,
        "audio_corrupt_count": audio_corrupt,
        "audio_quarantined_count": int(len(quarantined_df)),
        "audio_total_duration_hours": round(total_audio_duration_sec / 3600.0, 4),
        "audio_storage_mb": round(total_audio_bytes / (1024**2), 2),
        "image_target_total": int(sp_summary_df["image_target"].sum()),
        "images_downloaded_valid": int(len(img_valid)),
        "images_failed_attempts": int(len(failed_all_df[failed_all_df["modality"] == "image"])) if not failed_all_df.empty else 0,
        "image_storage_mb": round(total_image_bytes / (1024**2), 2),
        "total_storage_mb": round(total_bytes / (1024**2), 2),
        "total_storage_gb": round(total_bytes / (1024**3), 4),
        "duplicate_files": {
            "audio_manifest_duplicate_source_ids": int(audio_manifest_df["duplicate_source_id"].sum()),
            "audio_manifest_duplicate_urls": int(audio_manifest_df["duplicate_url"].sum()),
            "audio_downloaded_sha256_duplicates": audio_sha_dups,
            "image_downloaded_sha256_duplicates": image_sha_dups,
        },
        "registry_records": int(len(registry_df)),
        "species_breakdown": species_rows,
    }

    summary_json = reports_dir / "phase3a_download_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate Phase 3A figures from actual downloaded files
    sns.set_theme(style="whitegrid", context="notebook")
    created_figs: list[Path] = []

    # 1. Audio recordings per species
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_df = sp_summary_df.sort_values("audio_downloaded_valid", ascending=True)
    colors = ["#2a9d8f" if r == "KNOWN" else "#e76f51" for r in plot_df["role"]]
    ax.barh(plot_df["common_name"], plot_df["audio_downloaded_valid"], color=colors)
    ax.set_title("Phase 3A: Validated Downloaded Audio Recordings per Species")
    ax.set_xlabel("Validated OGG Recordings")
    fig.tight_layout()
    p1 = figures_dir / "01_audio_recordings_per_species.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created_figs.append(p1)

    # 2. Images per species
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_df2 = sp_summary_df.sort_values("images_downloaded_valid", ascending=True)
    colors2 = ["#2a9d8f" if r == "KNOWN" else "#e76f51" for r in plot_df2["role"]]
    ax.barh(plot_df2["common_name"], plot_df2["images_downloaded_valid"], color=colors2)
    ax.set_title("Phase 3A: Validated Downloaded Images per Species")
    ax.set_xlabel("Validated Images")
    fig.tight_layout()
    p2 = figures_dir / "02_images_per_species.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    created_figs.append(p2)

    # 3. Total audio duration per species (hours)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_df3 = sp_summary_df.sort_values("audio_duration_hours", ascending=True)
    ax.barh(plot_df3["common_name"], plot_df3["audio_duration_hours"], color="#264653")
    ax.set_title("Phase 3A: Total Downloaded Audio Duration per Species (Hours)")
    ax.set_xlabel("Duration (Hours)")
    fig.tight_layout()
    p3 = figures_dir / "03_audio_duration_per_species.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    created_figs.append(p3)

    # 4. Image resolution distribution
    if not img_valid.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        ax.scatter(img_valid["width"], img_valid["height"], alpha=0.45, s=20, color="#457b9d")
        ax.set_title(f"Phase 3A: Downloaded Image Resolution Distribution (n={len(img_valid)})")
        ax.set_xlabel("Width (px)")
        ax.set_ylabel("Height (px)")
        fig.tight_layout()
        p4 = figures_dir / "04_image_resolution_distribution.png"
        fig.savefig(p4, dpi=160)
        plt.close(fig)
        created_figs.append(p4)

    # 5. Recording quality distribution (actual downloaded audio)
    if not aud_valid.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        q_counts = aud_valid["quality_rating"].fillna(-1).value_counts().sort_index()
        ax.bar([str(k) if k >= 0 else "missing" for k in q_counts.index], q_counts.values, color="#1d3557")
        ax.set_title(f"Phase 3A: Downloaded Audio Quality Rating Distribution (n={len(aud_valid)})")
        ax.set_xlabel("Quality Rating")
        ax.set_ylabel("Recordings")
        fig.tight_layout()
        p5 = figures_dir / "05_recording_quality_distribution.png"
        fig.savefig(p5, dpi=160)
        plt.close(fig)
        created_figs.append(p5)

    # 6. Download success and failure counts
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cats = ["Audio Valid", "Audio Failed (429)", "Audio Pending", "Image Valid", "Image Failed"]
    vals = [
        summary["audio_downloaded_valid"],
        summary["audio_failed_or_corrupt"],
        summary["audio_pending_unattempted"],
        summary["images_downloaded_valid"],
        summary["images_failed_attempts"],
    ]
    ax.bar(cats, vals, color=["#2a9d8f", "#e63946", "#adb5bd", "#457b9d", "#f4a261"])
    ax.set_title("Phase 3A: Download Success vs. Failure Counts")
    ax.set_ylabel("File / Attempt Count")
    fig.tight_layout()
    p6 = figures_dir / "06_download_success_failure.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    created_figs.append(p6)

    # 7. Known vs unfamiliar sample counts
    fig, ax = plt.subplots(figsize=(8, 4.5))
    known_aud = int((aud_valid["observation_role"] == "KNOWN").sum()) if not aud_valid.empty else 0
    unfam_aud = int((aud_valid["observation_role"] == "UNFAMILIAR").sum()) if not aud_valid.empty else 0
    known_img = int((img_valid["observation_role"] == "KNOWN").sum()) if not img_valid.empty else 0
    unfam_img = int((img_valid["observation_role"] == "UNFAMILIAR").sum()) if not img_valid.empty else 0
    x = ["Audio (Known)", "Audio (Unfamiliar)", "Images (Known)", "Images (Unfamiliar)"]
    y = [known_aud, unfam_aud, known_img, unfam_img]
    ax.bar(x, y, color=["#2a9d8f", "#e76f51", "#264653", "#f4a261"])
    ax.set_title("Phase 3A: Known vs. Unfamiliar Validated Samples")
    ax.set_ylabel("Sample Count")
    fig.tight_layout()
    p7 = figures_dir / "07_known_vs_unfamiliar_counts.png"
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    created_figs.append(p7)

    # 8. Storage utilization (MB)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(["Audio (OGG)", "Images (iNat)"], [summary["audio_storage_mb"], summary["image_storage_mb"]], color=["#2a9d8f", "#457b9d"])
    ax.set_title(f"Phase 3A: Storage Utilization (Total = {summary['total_storage_mb']:.2f} MB)")
    ax.set_ylabel("Disk Size (MB)")
    fig.tight_layout()
    p8 = figures_dir / "08_storage_utilization.png"
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    created_figs.append(p8)

    # Markdown report
    md_lines = [
        "# ECHOES Phase 3A Dataset Acquisition Report",
        "",
        "## 1. Acquisition Summary (Actual Verified Counts)",
        f"- **Audio Manifest Total (14 species):** {summary['audio_manifest_total']:,}",
        f"- **Actual Validated Audio Downloaded:** {summary['audio_downloaded_valid']:,}",
        f"- **Audio Failed (HTTP 429 Rate Limit):** {summary['audio_failed_or_corrupt']:,}",
        f"- **Audio Pending (Unattempted after 429 cutoff):** {summary['audio_pending_unattempted']:,}",
        f"- **Quarantined Audio Recordings (Secondary Unfamiliar Overlap):** {summary['audio_quarantined_count']}",
        f"- **Audio Total Duration:** {summary['audio_total_duration_hours']:.3f} hours",
        f"- **Audio Storage:** {summary['audio_storage_mb']:.2f} MB",
        f"- **Target Images:** {summary['image_target_total']:,}",
        f"- **Actual Validated Images Downloaded:** {summary['images_downloaded_valid']:,}",
        f"- **Image Storage:** {summary['image_storage_mb']:.2f} MB",
        f"- **Total Media Storage:** {summary['total_storage_mb']:.2f} MB ({summary['total_storage_gb']:.4f} GB)",
        f"- **Unified Registry Records (`dataset_registry.csv`):** {summary['registry_records']:,}",
        "",
        "## 2. Species-Wise Breakdown",
        "| Species | Common Name | Role | Audio Target | Audio Valid | Quarantined | Audio Hours | Audio MB | Image Target | Images Valid | Images MB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in species_rows:
        md_lines.append(
            f"| `{r['species_code']}` | {r['common_name']} | {r['role']} | "
            f"{r['audio_manifest_target']} | {r['audio_downloaded_valid']} | {r['audio_quarantined_in_manifest']} | "
            f"{r['audio_duration_hours']:.3f} | {r['audio_mb']:.2f} | "
            f"{r['image_target']} | {r['images_downloaded_valid']} | {r['images_mb']:.2f} |"
        )

    md_path = reports_dir / "phase3a_dataset_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary["figures_created"] = [str(p) for p in created_figs]
    return summary


def main() -> int:
    summary = generate_phase3a_outputs(PROJECT_ROOT)
    print(f"Phase 3A report generated: audio={summary['audio_downloaded_valid']}, images={summary['images_downloaded_valid']}, registry={summary['registry_records']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
