"""Analyse and selectively acquire Western Ghats annotated soundscapes (Zenodo 16881041)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.soundscapes import (  # noqa: E402
    analyse_soundscape_metadata,
    fetch_zenodo_metadata,
    select_representative_soundscapes,
    selectively_extract_soundscapes,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Western Ghats soundscape acquisition (Zenodo 16881041)")
    parser.add_argument("--target-count", type=int, default=100, help="Base selective soundscape count (default: 100)")
    parser.add_argument(
        "--include-known-species",
        action="store_true",
        help="Preserve existing selected recordings and additionally extract all recordings with known species.",
    )
    args = parser.parse_args()

    ss_root = PROJECT_ROOT / "datasets" / "raw" / "soundscapes" / "western_ghats"
    meta_dir = ss_root / "metadata"
    audio_dir = ss_root / "audio"
    species_yaml = PROJECT_ROOT / "configs" / "species.yaml"
    manifest_csv = PROJECT_ROOT / "datasets" / "metadata" / "soundscape_manifest.csv"

    existing_selected: set[str] = set()
    if manifest_csv.is_file():
        prev_df = pd.read_csv(manifest_csv, low_memory=False)
        if "selected_for_download" in prev_df.columns:
            existing_selected = set(
                prev_df.loc[prev_df["selected_for_download"].fillna(False), "filename"]
                .dropna()
                .astype(str)
            )

    record = fetch_zenodo_metadata(meta_dir)
    rec_df, overlap_df, summary = analyse_soundscape_metadata(meta_dir, species_yaml)
    selected_df = select_representative_soundscapes(
        rec_df,
        target_count=args.target_count,
        existing_selected=existing_selected,
        include_all_known=args.include_known_species,
    )
    final_df = selectively_extract_soundscapes(selected_df, record, audio_dir, PROJECT_ROOT)

    overlap_csv = PROJECT_ROOT / "reports" / "soundscape_species_overlap.csv"
    analysis_json = PROJECT_ROOT / "reports" / "soundscape_analysis.json"
    coverage_md = PROJECT_ROOT / "reports" / "soundscape_coverage_report.md"

    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    overlap_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(manifest_csv, index=False, encoding="utf-8")
    overlap_df.to_csv(overlap_csv, index=False, encoding="utf-8")

    valid_dl = final_df[final_df["validation_status"] == "VALID"]

    # Compute exact per-species representation in downloaded soundscapes
    sp_coverage_rows = []
    for _, sp_row in overlap_df[overlap_df["in_echoes_selected_14"]].iterrows():
        code = str(sp_row["echoes_species_code"])
        role = str(sp_row["echoes_role"])
        dl_files = int(
            valid_dl["known_species_present"].fillna("").str.contains(rf"\b{code}\b", regex=True).sum()
            if role == "KNOWN"
            else valid_dl["unfamiliar_species_present"].fillna("").str.contains(rf"\b{code}\b", regex=True).sum()
        )
        sp_coverage_rows.append(
            {
                "species_code": code,
                "common_name": sp_row["common_name"],
                "role": role,
                "metadata_recordings": int(sp_row["recording_count"]),
                "metadata_boxes": int(sp_row["annotation_boxes"]),
                "downloaded_recordings": dl_files,
            }
        )

    summary.update(
        {
            "target_subset_count": int(final_df["selected_for_download"].sum()),
            "downloaded_valid_count": int(len(valid_dl)),
            "downloaded_with_temporal_overlap": int(valid_dl["has_temporal_overlap"].sum()) if not valid_dl.empty else 0,
            "downloaded_with_known_species": int(valid_dl["has_known_species"].sum()) if not valid_dl.empty else 0,
            "downloaded_with_unfamiliar_species": int(valid_dl["has_unfamiliar_species"].sum()) if not valid_dl.empty else 0,
            "downloaded_duration_hours": round(float(valid_dl["duration_sec"].fillna(0).sum()) / 3600.0, 4) if not valid_dl.empty else 0.0,
            "downloaded_storage_mb": round(float(valid_dl["file_size_bytes"].fillna(0).sum()) / (1024**2), 2) if not valid_dl.empty else 0.0,
            "full_labeled_zip_bytes": 9492839299,
            "full_unlabeled_zip_bytes": 40334255538,
            "selective_range_extraction_used": True,
            "selected_species_downloaded_coverage": sp_coverage_rows,
        }
    )
    analysis_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Western Ghats Soundscape Coverage Report (Phase 3C Corrected)",
        "",
        f"- **Total Annotated Soundscapes in Metadata:** {summary['total_annotated_recordings']:,}",
        f"- **Total Downloaded & Validated Soundscapes:** {summary['downloaded_valid_count']} (`{summary['downloaded_duration_hours']} hrs`, `{summary['downloaded_storage_mb']} MB`)",
        f"- **Downloaded Recordings with Known Species:** {summary['downloaded_with_known_species']}",
        f"- **Downloaded Recordings with Unfamiliar Species:** {summary['downloaded_with_unfamiliar_species']}",
        f"- **Downloaded Recordings with Verified Temporal Call Overlap:** {summary['downloaded_with_temporal_overlap']}",
        "",
        "## Selected 14 Species Representation in Downloaded Soundscapes",
        "| Code | Common Name | Role | Metadata Recordings | Metadata Boxes | Downloaded Recordings |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in sp_coverage_rows:
        md_lines.append(
            f"| `{r['species_code']}` | {r['common_name']} | {r['role']} | "
            f"{r['metadata_recordings']} | {r['metadata_boxes']} | **{r['downloaded_recordings']}** |"
        )
    coverage_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"Soundscapes validated: {summary['downloaded_valid_count']}/{summary['target_subset_count']} "
        f"(known={summary['downloaded_with_known_species']}, unfamiliar={summary['downloaded_with_unfamiliar_species']}, "
        f"overlap={summary['downloaded_with_temporal_overlap']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
