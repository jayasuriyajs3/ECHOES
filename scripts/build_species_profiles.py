"""Generate evidence-based ecological profiles from cleaned GBIF occurrence records."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.ecology.species_profiles import generate_species_profiles  # noqa: E402


def run_profile_generation(project_root: Path = PROJECT_ROOT) -> dict:
    species_cfg_path = project_root / "configs" / "species.yaml"
    cleaned_csv = project_root / "datasets" / "processed" / "ecological" / "gbif_cleaned.csv"
    quality_json = project_root / "reports" / "ecological_data_quality.json"
    metadata_dir = project_root / "datasets" / "metadata"

    with species_cfg_path.open("r", encoding="utf-8") as fh:
        species_list = list(yaml.safe_load(fh).get("species") or [])

    cleaned_df = pd.read_csv(cleaned_csv, low_memory=False)
    quality_report = {}
    if quality_json.exists():
        with quality_json.open("r", encoding="utf-8") as fh:
            quality_report = json.load(fh)

    res = generate_species_profiles(
        species_list=species_list,
        cleaned_df=cleaned_df,
        quality_report=quality_report,
        metadata_dir=metadata_dir,
    )
    print(
        f"Generated ecological profiles: {len(res['known_profiles'])} known species "
        f"(operational), {len(res['unfamiliar_profiles'])} held-out unfamiliar species "
        f"(isolated in unfamiliar_ecological_profiles.json)."
    )
    return res


if __name__ == "__main__":
    run_profile_generation()
