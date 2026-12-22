"""Clean GBIF raw ecological occurrences and detect iNaturalist image overlaps."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.ecology.ecological_cleaner import (  # noqa: E402
    clean_ecological_dataframe,
    load_inaturalist_overlap_index,
)


def run_cleaning(project_root: Path = PROJECT_ROOT) -> dict:
    raw_csv = project_root / "datasets" / "raw" / "ecological" / "gbif" / "gbif_occurrences_raw.csv"
    taxonomy_json = project_root / "datasets" / "raw" / "ecological" / "gbif" / "taxonomy_resolution.json"
    image_manifest_csv = project_root / "datasets" / "metadata" / "image_download_manifest.csv"

    processed_dir = project_root / "datasets" / "processed" / "ecological"
    processed_dir.mkdir(parents=True, exist_ok=True)
    cleaned_csv = processed_dir / "gbif_cleaned.csv"
    excluded_csv = processed_dir / "gbif_excluded.csv"
    report_json = project_root / "reports" / "ecological_data_quality.json"
    report_json.parent.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        raise FileNotFoundError(f"Missing raw GBIF occurrences CSV: {raw_csv}")

    raw_df = pd.read_csv(raw_csv, low_memory=False)
    taxonomy_map = {}
    if taxonomy_json.exists():
        with taxonomy_json.open("r", encoding="utf-8") as fh:
            for item in json.load(fh):
                taxonomy_map[item["species_code"]] = item

    overlap_index = load_inaturalist_overlap_index(image_manifest_csv)
    cleaned_df, excluded_df, quality_report = clean_ecological_dataframe(
        raw_df=raw_df,
        taxonomy_map=taxonomy_map,
        inat_overlap_index=overlap_index,
    )

    cleaned_df.to_csv(cleaned_csv, index=False)
    excluded_df.to_csv(excluded_csv, index=False)

    full_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "raw_csv": str(raw_csv),
            "image_manifest_csv": str(image_manifest_csv),
            "indexed_inat_observation_ids": len(overlap_index["observation_ids"]),
        },
        "outputs": {
            "cleaned_csv": str(cleaned_csv),
            "excluded_csv": str(excluded_csv),
        },
        **quality_report,
    }
    with report_json.open("w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2, ensure_ascii=False)

    print(
        f"Ecological cleaning complete: {quality_report['valid_records']}/{quality_report['total_raw_records']} "
        f"valid records retained ({quality_report['excluded_records']} excluded)."
    )
    return full_report


if __name__ == "__main__":
    run_cleaning()
