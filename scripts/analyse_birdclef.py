"""CLI script to analyse BirdCLEF 2024 metadata and export Phase 2 reports."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.birdclef import analyse_birdclef_metadata  # noqa: E402


def render_quality_markdown(species_df, summary: dict) -> str:
    """Render a concise Markdown data-quality report from actual CSV statistics."""
    geo = summary["geographical_distribution"]
    imb = summary["class_imbalance"]
    dups = summary["duplicates"]

    lines = [
        "# BirdCLEF 2024 Metadata Quality Report",
        "",
        "## 1. Dataset Overview",
        f"- **Source file:** `{summary['source_file']}`",
        f"- **Total recordings:** {summary['total_recordings']:,}",
        f"- **Unique primary species:** {summary['unique_primary_species']}",
        f"- **Unique recording authors:** {summary['unique_authors_total']:,}",
        f"- **Recordings containing secondary labels:** {summary['recordings_with_secondary_labels']:,}",
        f"- **Secondary-only codes absent from `primary_label`:** {summary['secondary_labels_not_in_primary']}",
        "",
        "## 2. Class Imbalance & Species Sufficiency",
        f"- **Min / Median / Mean / Max primary recordings:** {imb['min_primary_recordings']} / {imb['median_primary_recordings']} / {imb['mean_primary_recordings']} / {imb['max_primary_recordings']}",
        f"- **Imbalance ratio (max / min):** {imb['imbalance_ratio_max_to_min']}",
        f"- **Gini coefficient:** {imb['gini_coefficient']}",
        f"- **Species with >= 100 primary recordings:** {imb['species_ge_100_primary']}",
        f"- **Species with >= 50 primary recordings:** {imb['species_ge_50_primary']}",
        f"- **Species with < 20 primary recordings:** {imb['species_lt_20_primary']}",
        "",
        "## 3. Missing Values & Duplicates",
        f"- **Exact duplicate rows:** {dups['exact_duplicate_rows']}",
        f"- **Duplicate filenames:** {dups['duplicate_filenames']}",
        f"- **Duplicate URLs:** {dups['duplicate_urls']}",
        "",
        "| Column | Missing Count | Missing % |",
        "|---|---:|---:|",
    ]
    for col, count in summary["missing_values"].items():
        pct = summary["missing_percentages"][col]
        lines.append(f"| `{col}` | {count:,} | {pct:.3f}% |")

    lines.extend(
        [
            "",
            "## 4. Geographical Coverage (Bounding-Box Estimates)",
            f"- **Recordings with coordinates:** {geo['recordings_with_coords']:,} (missing: {geo['recordings_missing_coords']:,})",
            f"- **India bounding box:** {geo['india_bbox_recordings']:,}",
            f"- **Western Ghats bounding box:** {geo['western_ghats_bbox_recordings']:,}",
            f"- **Nilgiris bounding box:** {geo['nilgiris_bbox_recordings']:,}",
            "",
            "## 5. Rating (Quality) Distribution",
            "| Rating | Recording Count |",
            "|---|---:|",
        ]
    )
    for rating_val, cnt in summary["rating_distribution"].items():
        lines.append(f"| {rating_val} | {cnt:,} |")

    lines.extend(
        [
            "",
            "## 6. Recording Licence Distribution",
            "| Licence | Recording Count |",
            "|---|---:|",
        ]
    )
    for lic, cnt in summary["license_distribution"].items():
        lines.append(f"| {lic} | {cnt:,} |")

    lines.extend(
        [
            "",
            "## 7. Top 20 Species by Primary Recording Count",
            "| Primary Label | Common Name | Scientific Name | Primary | Secondary-Only | Authors | India BBox | WG BBox |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in species_df.head(20).iterrows():
        lines.append(
            f"| `{row['primary_label']}` | {row['common_name']} | *{row['scientific_name']}* | "
            f"{row['primary_recordings']} | {row['secondary_only_recordings']} | "
            f"{row['unique_authors']} | {row['india_bbox_recordings']} | {row['western_ghats_bbox_recordings']} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    train_csv = PROJECT_ROOT / "datasets" / "metadata" / "train_metadata.csv"
    tax_csv = PROJECT_ROOT / "datasets" / "metadata" / "eBird_Taxonomy_v2021.csv"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not train_csv.is_file():
        print(f"ERROR: Missing BirdCLEF metadata file: {train_csv}", file=sys.stderr)
        return 1

    species_df, summary = analyse_birdclef_metadata(train_csv, tax_csv if tax_csv.is_file() else None)

    csv_out = reports_dir / "birdclef_analysis.csv"
    json_out = reports_dir / "birdclef_summary.json"
    md_out = reports_dir / "birdclef_data_quality.md"

    species_df.to_csv(csv_out, index=False, encoding="utf-8")
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_out.write_text(render_quality_markdown(species_df, summary), encoding="utf-8")

    print(f"Analysed {summary['total_recordings']:,} recordings across {summary['unique_primary_species']} primary species.")
    print(f"Wrote: {csv_out}")
    print(f"Wrote: {json_out}")
    print(f"Wrote: {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
