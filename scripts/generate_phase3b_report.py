"""Generate Phase 3B summary JSON, Markdown report, and 6 verified visualizations."""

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


def generate_phase3b_outputs(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    meta_dir = project_root / "datasets" / "metadata"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures" / "phase3b"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    reg_df = pd.read_csv(meta_dir / "dataset_registry.csv", low_memory=False)
    esc50_df = pd.read_csv(meta_dir / "esc50_manifest.csv", low_memory=False)
    esc50_sum = json.loads((reports_dir / "esc50_analysis.json").read_text(encoding="utf-8"))
    ss_df = pd.read_csv(meta_dir / "soundscape_manifest.csv", low_memory=False)
    ss_overlap_df = pd.read_csv(reports_dir / "soundscape_species_overlap.csv", low_memory=False)
    ss_sum = json.loads((reports_dir / "soundscape_analysis.json").read_text(encoding="utf-8"))
    cam_df = pd.read_csv(meta_dir / "camera_trap_manifest.csv", low_memory=False)
    cam_sum = json.loads((reports_dir / "camera_trap_analysis.json").read_text(encoding="utf-8"))
    integrity = (
        json.loads((reports_dir / "phase3b_integrity_check.json").read_text(encoding="utf-8"))
        if (reports_dir / "phase3b_integrity_check.json").is_file()
        else {}
    )

    sns.set_theme(style="whitegrid", context="notebook")
    created_figs: list[Path] = []

    # 1. Environmental noise category distribution (ESC-50)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    esc_counts = esc50_df[esc50_df["validation_status"] == "VALID"]["echoes_noise_group"].value_counts()
    colors_esc = [
        "#2a9d8f" if g in {"NATURAL_ENVIRONMENTAL", "ANTHROPOGENIC"} else "#e76f51" if g == "BIRD_RELATED" else "#457b9d"
        for g in esc_counts.index
    ]
    ax.barh(esc_counts.index.tolist(), esc_counts.values.tolist(), color=colors_esc)
    ax.set_title(f"Phase 3B: ESC-50 Validated Recordings by Category (n={int(esc_counts.sum())})")
    ax.set_xlabel("Validated Audio Clips")
    fig.tight_layout()
    p1 = figures_dir / "01_esc50_noise_categories.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created_figs.append(p1)

    # 2. Soundscape species distribution (selected ECHOES 14 species found in soundscapes)
    fig, ax = plt.subplots(figsize=(10, 5))
    matched_sp = ss_overlap_df[ss_overlap_df["in_echoes_selected_14"]].sort_values("annotation_boxes", ascending=True)
    if not matched_sp.empty:
        c_ss = ["#2a9d8f" if r == "KNOWN" else "#e76f51" for r in matched_sp["echoes_role"]]
        ax.barh(matched_sp["common_name"], matched_sp["annotation_boxes"], color=c_ss)
    ax.set_title(f"Phase 3B: ECHOES Selected Species in Zenodo Soundscapes ({len(matched_sp)}/14 Species)")
    ax.set_xlabel("Annotated Bounding-Box Calls (all 1,115 metadata files)")
    fig.tight_layout()
    p2 = figures_dir / "02_soundscape_species_distribution.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    created_figs.append(p2)

    # 3. Overlapping calls comparison (Metadata full 1,115 vs Downloaded subset)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ss_valid = ss_df[ss_df["validation_status"] == "VALID"]
    cats_ov = [
        "All Metadata\nMulti-Species",
        "All Metadata\nTemporal Overlap",
        "Downloaded\nMulti-Species",
        "Downloaded\nTemporal Overlap",
    ]
    vals_ov = [
        int(ss_df["has_multi_species"].sum()),
        int(ss_df["has_temporal_overlap"].sum()),
        int(ss_valid["has_multi_species"].sum()),
        int(ss_valid["has_temporal_overlap"].sum()),
    ]
    ax.bar(cats_ov, vals_ov, color=["#89c2d9", "#2a6f97", "#f4a261", "#e76f51"])
    ax.set_title("Phase 3B: Soundscape Co-occurrence vs. Verified Temporal Call Overlap")
    ax.set_ylabel("Recording Count")
    fig.tight_layout()
    p3 = figures_dir / "03_soundscape_overlapping_calls.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    created_figs.append(p3)

    # 4. Camera-trap category distribution
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cam_valid = cam_df[cam_df["validation_status"] == "VALID"]
    cam_counts = cam_valid["scenario_bucket"].value_counts()
    ax.barh(cam_counts.index.tolist(), cam_counts.values.tolist(), color="#264653")
    ax.set_title(f"Phase 3B: Validated Camera-Trap Images by Scenario (n={len(cam_valid)})")
    ax.set_xlabel("Validated Images")
    fig.tight_layout()
    p4 = figures_dir / "04_camera_trap_categories.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    created_figs.append(p4)

    # 5. Dataset source distribution across unified registry
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    src_counts = reg_df["dataset_source"].value_counts()
    ax.barh(src_counts.index.tolist(), src_counts.values.tolist(), color="#2a9d8f")
    ax.set_title(f"Phase 3B: Unified Dataset Registry by Source (Total={len(reg_df):,})")
    ax.set_xlabel("Validated Media Records")
    fig.tight_layout()
    p5 = figures_dir / "05_dataset_source_distribution.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    created_figs.append(p5)

    # 6. Total storage utilization by source (MB)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    storage_by_src = (reg_df.groupby("dataset_source")["file_size_bytes"].sum() / (1024**2)).sort_values()
    ax.barh(storage_by_src.index.tolist(), storage_by_src.values.tolist(), color="#457b9d")
    total_mb = float(reg_df["file_size_bytes"].sum()) / (1024**2)
    ax.set_title(f"Phase 3B: Verified Media Storage by Source (Total={total_mb:.2f} MB)")
    ax.set_xlabel("Disk Size (MB)")
    fig.tight_layout()
    p6 = figures_dir / "06_total_storage_utilization.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    created_figs.append(p6)

    storage_gb = total_mb / 1024.0
    summary = {
        "registry_total_records": int(len(reg_df)),
        "registry_by_source": {str(k): int(v) for k, v in reg_df["dataset_source"].value_counts().items()},
        "registry_by_purpose": {str(k): int(v) for k, v in reg_df["dataset_purpose"].value_counts().items()},
        "registry_by_modality": {str(k): int(v) for k, v in reg_df["modality"].value_counts().items()},
        "total_storage_mb": round(total_mb, 2),
        "total_storage_gb": round(storage_gb, 4),
        "storage_by_source_mb": {str(k): round(float(v), 2) for k, v in storage_by_src.items()},
        "esc50": esc50_sum,
        "soundscapes": ss_sum,
        "camera_traps": cam_sum,
        "integrity_check": integrity,
        "figures_created": [str(p) for p in created_figs],
    }
    (reports_dir / "phase3b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# ECHOES Phase 3B Supplementary Dataset Report",
        "",
        "## 1. Combined Unified Registry Overview (Actual Validated Media)",
        f"- **Total Registered Media Files:** {len(reg_df):,}",
        f"- **Total Verified Media Storage:** {total_mb:.2f} MB ({storage_gb:.4f} GB)",
        f"- **Split Status:** All `UNASSIGNED`",
        "",
        "| Dataset Source | Media Files | Storage (MB) |",
        "|---|---:|---:|",
    ]
    for src, cnt in src_counts.items():
        mb = float(storage_by_src.get(src, 0.0))
        md.append(f"| `{src}` | {cnt:,} | {mb:.2f} |")

    md.extend(
        [
            "",
            "## 2. ESC-50 Environmental Noise",
            f"- **Validated Downloaded Clips:** {esc50_sum['validated_audio_count']:,} / {esc50_sum['total_metadata_rows']:,} ({esc50_sum['total_storage_mb']} MB, {esc50_sum['total_duration_hours']} hrs)",
            f"- **Clean Non-Bird Augmentation Eligible (`NATURAL_ENVIRONMENTAL` + `ANTHROPOGENIC`):** {esc50_sum['clean_non_bird_augmentation_eligible']:,}",
            f"- **Bird-Related Excluded from Noise Pool:** {esc50_sum['bird_related_excluded_count']:,}",
            f"- **Non-Target Biological Protected:** {esc50_sum['non_target_biological_count']:,}",
            "",
            "## 3. Western Ghats Annotated Soundscapes (Zenodo 16881041)",
            f"- **Metadata Analyzed:** {ss_sum['total_annotated_recordings']:,} recordings, {ss_sum['total_annotation_boxes']:,} annotation boxes, {ss_sum['total_species_in_soundscapes']} species",
            f"- **ECHOES Selected Species Overlap:** {ss_sum['overlapping_selected_species_count']}/14 (`{ss_sum['overlapping_known_species_count']}` known, `{ss_sum['overlapping_unfamiliar_species_count']}` unfamiliar)",
            f"- **Metadata Recordings with Verified Temporal Call Overlap:** {ss_sum['recordings_with_temporal_overlap']:,} / {ss_sum['total_annotated_recordings']:,}",
            f"- **Selectively Downloaded & Validated Soundscapes:** {ss_sum['downloaded_valid_count']} / {ss_sum['target_subset_count']} ({ss_sum['downloaded_storage_mb']} MB, {ss_sum['downloaded_duration_hours']} hrs)",
            f"- **Downloaded Recordings with Temporal Overlap:** {ss_sum['downloaded_with_temporal_overlap']} / {ss_sum['downloaded_valid_count']}",
            "",
            "## 4. Camera-Trap Evaluation Subset (LILA Caltech Camera Traps)",
            f"- **Validated Downloaded Images:** {cam_sum['validated_images']} / {cam_sum['requested_images']} ({cam_sum['total_storage_mb']} MB)",
            f"- **Unique Locations / Sequences:** {cam_sum['unique_locations']} / {cam_sum['unique_sequences']}",
            f"- **Category Buckets:** {cam_sum['bucket_distribution']}",
        ]
    )
    (reports_dir / "phase3b_dataset_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    summary = generate_phase3b_outputs(PROJECT_ROOT)
    print(f"Phase 3B report generated: registry_total={summary['registry_total_records']}, total_gb={summary['total_storage_gb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
