"""Prepare leakage-safe TRAIN-only Adaption AI input metadata foundation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.ecology.plausibility import HOLDOUT_UNFAMILIAR_SPECIES  # noqa: E402


def build_adaption_training_metadata(project_root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Create datasets/adaption/input/training_metadata.csv strictly from TRAIN splits."""
    splits_dir = project_root / "datasets" / "splits"
    reports_dir = project_root / "reports"
    meta_dir = project_root / "datasets" / "metadata"
    out_dir = project_root / "datasets" / "adaption" / "input"
    out_dir.mkdir(parents=True, exist_ok=True)

    aud_train = pd.read_csv(splits_dir / "audio_train.csv", low_memory=False)
    img_train = pd.read_csv(splits_dir / "image_train.csv", low_memory=False)
    aud_qa = pd.read_csv(reports_dir / "audio_quality_assessment.csv", low_memory=False).set_index("observation_id").to_dict(orient="index")
    img_qa = pd.read_csv(reports_dir / "image_quality_assessment.csv", low_memory=False).set_index("observation_id").to_dict(orient="index")

    known_eco = {}
    eco_path = meta_dir / "known_ecological_profiles.json"
    if eco_path.is_file():
        known_eco = json.loads(eco_path.read_text(encoding="utf-8")).get("species_profiles", {})

    rows: list[dict[str, Any]] = []
    for df, mod in ((aud_train, "audio"), (img_train, "image")):
        # Strict leakage check: refuse non-TRAIN or held-out unfamiliar species
        assert (df["split_status"] == "TRAIN").all(), f"Non-TRAIN row found in {mod}_train.csv"
        assert not df["species_code"].isin(HOLDOUT_UNFAMILIAR_SPECIES).any(), f"Unfamiliar species leaked into {mod}_train.csv"

        qa_lookup = aud_qa if mod == "audio" else img_qa
        for _, r in df.iterrows():
            oid = str(r["observation_id"])
            sp = str(r["species_code"])
            qa = qa_lookup.get(oid, {})
            eco = known_eco.get(sp, {})
            rows.append(
                {
                    "observation_id": oid,
                    "split_status": "TRAIN",
                    "modality": mod,
                    "species_code": sp,
                    "common_name": r.get("common_name"),
                    "scientific_name": r.get("scientific_name"),
                    "dataset_source": r.get("dataset_source"),
                    "split_group_id": r.get("split_group_id"),
                    "quality_flags": qa.get("quality_flags", r.get("quality_flags", "CLEAN")),
                    "duration_sec": r.get("duration_sec") if mod == "audio" else None,
                    "silence_pct": qa.get("silence_pct") if mod == "audio" else None,
                    "rms_energy": qa.get("rms_energy") if mod == "audio" else None,
                    "blur_laplacian_var": qa.get("blur_laplacian_var") if mod == "image" else None,
                    "brightness_mean": qa.get("brightness_mean") if mod == "image" else None,
                    "latitude": r.get("latitude"),
                    "longitude": r.get("longitude"),
                    "eco_valid_gbif_count": eco.get("valid_observation_count"),
                    "eco_western_ghats_count": eco.get("western_ghats_observation_count"),
                    "eco_nilgiris_count": eco.get("nilgiris_observation_count"),
                    "eco_reliability": eco.get("reference_reliability"),
                }
            )

    out_df = pd.DataFrame(rows)
    out_csv = out_dir / "training_metadata.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Wrote TRAIN-only Adaption metadata foundation: {out_csv} ({len(out_df)} rows)")
    return out_df


if __name__ == "__main__":
    build_adaption_training_metadata()
