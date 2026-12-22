"""Shortlist 10 known and 4 unfamiliar bird species and update YAML configs."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from check_image_availability import INITIAL_NAMED_CANDIDATES  # noqa: E402
from echoes.ingestion.species_selection import (  # noqa: E402
    build_species_availability_matrix,
    select_known_and_unfamiliar_species,
)


def _row_to_species_entry(row: pd.Series) -> dict[str, Any]:
    return {
        "primary_label": str(row["primary_label"]),
        "common_name": str(row["common_name"]),
        "scientific_name": str(row["scientific_name"]),
        "ebird_order": str(row["ebird_order"]),
        "ebird_family": str(row["ebird_family"]),
        "inat_taxon_id": int(row["inat_taxon_id"]) if pd.notna(row["inat_taxon_id"]) else None,
        "role": str(row["selection_role"]),
        "verified_audio_primary": int(row["primary_audio_recordings"]),
        "verified_audio_secondary_only": int(row["secondary_only_audio"]),
        "verified_audio_authors": int(row["unique_audio_authors"]),
        "verified_audio_wg_bbox": int(row["wg_audio_recordings"]),
        "verified_inat_eligible_photos": int(row["eligible_licensed_photos"]),
        "verified_inat_india_photos": int(row["india_eligible_photos"]),
        "verified_inat_wg_photos": int(row["wg_eligible_photos"]),
        "downloaded_validated_images": 0,
        "composite_score": float(row["composite_score"]),
    }


def render_selection_report(matrix_df: pd.DataFrame, summary: dict[str, Any]) -> str:
    known_df = matrix_df[matrix_df["selection_status"] == "SELECTED_KNOWN"]
    unfam_df = matrix_df[matrix_df["selection_status"] == "SELECTED_UNFAMILIAR"]
    reserve_df = matrix_df[matrix_df["selection_status"] == "CANDIDATE_RESERVE"]
    other_df = matrix_df[
        ~matrix_df["selection_status"].isin({"SELECTED_KNOWN", "SELECTED_UNFAMILIAR", "CANDIDATE_RESERVE"})
    ]

    lines = [
        "# ECHOES Phase 2 Species Selection Report",
        "",
        "## 1. Transparent Scoring Methodology",
        "Each candidate species is scored on a 0–100 composite index from verified metadata only:",
        "- **Audio availability (25 pts):** Primary BirdCLEF 2024 recordings (`target = 120`).",
        "- **Image availability (20 pts):** iNaturalist Research-Grade eligible CC-licensed photos globally (`60%`, `target = 200`) and in India (`40%`, `target = 100`).",
        "- **Recording quality (15 pts):** Share of recordings rated `>= 3.5` plus mean rating.",
        "- **Contributor diversity (15 pts):** Unique BirdCLEF recording authors (`target = 45`).",
        "- **Regional relevance (15 pts):** Western Ghats & India audio recordings plus Western Ghats eligible photos.",
        "- **Ecological metadata completeness (10 pts):** Share of recordings with coordinates plus Western Ghats photo coverage.",
        "",
        "Selection constraints enforce multi-order diversity, sibling/confusable species pairs (avoiding trivially easy classes), and an unfamiliar split combining both **same-family lookalikes/soundalikes** and **taxonomically distinct** species.",
        "",
        f"## 2. Selected Known Species ({len(known_df)})",
        "| Code | Common Name | Scientific Name | Family | Primary Audio | Authors | WG Audio | Eligible Photos (iNat) | India Photos | WG Photos | Score |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in known_df.iterrows():
        lines.append(
            f"| `{r['primary_label']}` | {r['common_name']} | *{r['scientific_name']}* | {r['ebird_family']} | "
            f"{r['primary_audio_recordings']} | {r['unique_audio_authors']} | {r['wg_audio_recordings']} | "
            f"{r['eligible_licensed_photos']:,} | {r['india_eligible_photos']:,} | {r['wg_eligible_photos']:,} | {r['composite_score']} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Selected Held-Out Unfamiliar Species ({len(unfam_df)})",
            "| Code | Common Name | Scientific Name | Relation to Known Set | Primary Audio | Authors | WG Audio | Eligible Photos (iNat) | WG Photos | Score |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in unfam_df.iterrows():
        lines.append(
            f"| `{r['primary_label']}` | {r['common_name']} | *{r['scientific_name']}* | {r['selection_role']} | "
            f"{r['primary_audio_recordings']} | {r['unique_audio_authors']} | {r['wg_audio_recordings']} | "
            f"{r['eligible_licensed_photos']:,} | {r['wg_eligible_photos']:,} | {r['composite_score']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Reserve & Rejected / Unverified Initial Candidates",
            "| Code | Common Name | Status | Primary Audio | Eligible Photos | Reason |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for _, r in pd.concat([reserve_df.head(10), other_df]).iterrows():
        lines.append(
            f"| `{r['primary_label']}` | {r['common_name']} | `{r['selection_status']}` | "
            f"{r['primary_audio_recordings']} | {r['eligible_licensed_photos']:,} | {r['selection_reason']} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    reports_dir = PROJECT_ROOT / "reports"
    configs_dir = PROJECT_ROOT / "configs"
    birdclef_csv = reports_dir / "birdclef_analysis.csv"
    image_csv = reports_dir / "image_availability.csv"

    if not birdclef_csv.is_file() or not image_csv.is_file():
        print("ERROR: Run analyse_birdclef.py and check_image_availability.py first.", file=sys.stderr)
        return 1

    birdclef_df = pd.read_csv(birdclef_csv)
    image_df = pd.read_csv(image_csv)
    initial_labels = {item["primary_label"] for item in INITIAL_NAMED_CANDIDATES}

    matrix_df = build_species_availability_matrix(birdclef_df, image_df, initial_labels)
    scored_df, summary = select_known_and_unfamiliar_species(matrix_df)

    matrix_out = reports_dir / "species_availability_matrix.csv"
    report_out = reports_dir / "species_selection_report.md"
    scored_df.to_csv(matrix_out, index=False, encoding="utf-8")
    report_out.write_text(render_selection_report(scored_df, summary), encoding="utf-8")

    # Export configs/species_candidates.yaml
    candidates_payload = {
        "generated_by": "scripts/select_species.py",
        "selection_summary": summary,
        "candidates": [
            {
                **_row_to_species_entry(row),
                "selection_status": str(row["selection_status"]),
                "selection_reason": str(row["selection_reason"]),
            }
            for _, row in scored_df.iterrows()
        ],
    }
    (configs_dir / "species_candidates.yaml").write_text(
        yaml.safe_dump(candidates_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Update configs/species.yaml only with verified KNOWN and UNFAMILIAR selections
    verified_known = [
        _row_to_species_entry(row)
        for _, row in scored_df[scored_df["selection_status"] == "SELECTED_KNOWN"].iterrows()
    ]
    verified_unfamiliar = [
        _row_to_species_entry(row)
        for _, row in scored_df[scored_df["selection_status"] == "SELECTED_UNFAMILIAR"].iterrows()
    ]

    species_yaml_payload = {
        "region": {
            "primary_focus": ["Western Ghats", "Nilgiris"],
            "taxonomic_focus": "Aves (Birds)",
        },
        "selection_criteria": {
            "require_real_audio": True,
            "require_real_images": True,
            "require_ecological_metadata": True,
            "minimum_samples_per_modality": {
                "known_audio_min": 100,
                "known_image_min": 150,
                "unfamiliar_audio_min": 45,
                "unfamiliar_image_min": 100,
            },
        },
        "species": verified_known + verified_unfamiliar,
        "known_species_ids": [item["primary_label"] for item in verified_known],
        "holdout_unfamiliar_species_ids": [item["primary_label"] for item in verified_unfamiliar],
        "environmental_noise_classes": [
            "rain",
            "wind",
            "thunderstorm",
            "insects",
            "crickets",
            "water_drops",
            "chainsaw",
            "engine",
            "helicopter",
            "footsteps",
        ],
    }
    (configs_dir / "species.yaml").write_text(
        yaml.safe_dump(species_yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    print(f"Selected {summary['known_count']} known and {summary['unfamiliar_count']} unfamiliar species.")
    print(f"Known IDs     : {summary['selected_known']}")
    print(f"Unfamiliar IDs: {summary['selected_unfamiliar']}")
    print(f"Wrote: {matrix_out}")
    print(f"Wrote: {report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
