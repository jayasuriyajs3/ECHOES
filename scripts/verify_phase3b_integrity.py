"""Data integrity and cross-dataset leakage verification for Phase 3B."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def verify_phase3b_integrity(project_root: Path = PROJECT_ROOT, decode_all: bool = True) -> dict[str, Any]:
    """Verify files on disk, decoding, duplicate protection, quarantine, and leakage rules."""
    meta_dir = project_root / "datasets" / "metadata"
    reg_df = pd.read_csv(meta_dir / "dataset_registry.csv", low_memory=False)
    species_cfg = yaml.safe_load((project_root / "configs" / "species.yaml").read_text(encoding="utf-8"))
    known_ids = set(species_cfg.get("known_species_ids", []))
    unfam_ids = set(species_cfg.get("holdout_unfamiliar_species_ids", []))

    missing_files: list[str] = []
    decode_errors: list[str] = []

    for _, r in reg_df.iterrows():
        rel = str(r["local_path"])
        abs_path = project_root / rel
        if not abs_path.is_file():
            missing_files.append(rel)
            continue
        if decode_all:
            if r["modality"] == "audio":
                try:
                    info = sf.info(str(abs_path))
                    if info.duration <= 0 or info.samplerate <= 0:
                        decode_errors.append(f"invalid_audio:{rel}")
                except Exception as exc:
                    decode_errors.append(f"audio_err:{rel}:{exc}")
            elif r["modality"] == "image":
                try:
                    with Image.open(abs_path) as im:
                        im.verify()
                except Exception as exc:
                    decode_errors.append(f"image_err:{rel}:{exc}")

    # Check quarantine, unfamiliar protection, and supplementary isolation
    quarantine_violations = int(
        reg_df.loc[reg_df["dataset_purpose"] == "QUARANTINE", "training_eligible"].sum()
    )
    unfamiliar_train_violations = int(
        reg_df.loc[
            reg_df["species_code"].isin(unfam_ids) & reg_df["training_eligible"],
        ].shape[0]
    )
    bird_noise_aug_violations = int(
        reg_df.loc[
            (reg_df["dataset_source"] == "ESC-50")
            & (reg_df["observation_role"].isin(["BIRD_RELATED", "NON_TARGET_BIOLOGICAL"]))
            & (reg_df["augmentation_eligible"]),
        ].shape[0]
    )
    supplementary_species_leak = int(
        reg_df.loc[
            reg_df["dataset_source"].isin(
                ["ESC-50", "Zenodo-WG-Soundscapes-16881041", "LILA-CaltechCameraTraps"]
            )
            & reg_df["species_code"].notna()
        ].shape[0]
    )
    soundscape_train_violations = int(
        reg_df.loc[
            (reg_df["dataset_purpose"] == "SOUNDSCAPE_EVALUATION") & reg_df["training_eligible"]
        ].shape[0]
    )
    camera_train_violations = int(
        reg_df.loc[
            (reg_df["dataset_purpose"] == "CAMERA_TRAP_EVALUATION") & reg_df["training_eligible"]
        ].shape[0]
    )
    duplicate_obs_ids = int(reg_df["observation_id"].duplicated().sum())
    duplicate_local_paths = int(reg_df["local_path"].duplicated().sum())
    missing_licences = int(reg_df["licence"].isna().sum() + (reg_df["licence"].astype(str).str.strip() == "").sum())
    phase3d_splits_done = (project_root / "datasets" / "splits" / "split_summary.json").is_file()
    if phase3d_splits_done:
        valid_splits = {
            "TRAIN",
            "VALIDATION",
            "TEST",
            "UNFAMILIAR_TEST",
            "NOISE_TRAIN",
            "NOISE_VALIDATION",
            "NOISE_TEST",
            "SOUNDSCAPE_EVALUATION",
            "CAMERA_TRAP_EVALUATION",
            "QUARANTINE",
        }
        splits_ok = bool(reg_df["split_status"].isin(valid_splits).all())
    else:
        splits_ok = bool((reg_df["split_status"] == "UNASSIGNED").all())

    # Cross-dataset overlap diagnostics
    bc_count = int((reg_df["dataset_source"] == "BirdCLEF-2024").sum())
    inat_count = int((reg_df["dataset_source"] == "iNaturalist").sum())
    esc50_sha_dups = int(
        reg_df.loc[reg_df["dataset_source"] == "ESC-50", "sha256"].dropna().duplicated().sum()
    )

    result = {
        "total_registered_records": int(len(reg_df)),
        "phase3a_preserved_records": bc_count + inat_count,
        "missing_files_count": len(missing_files),
        "decode_errors_count": len(decode_errors),
        "duplicate_observation_ids": duplicate_obs_ids,
        "duplicate_local_paths": duplicate_local_paths,
        "esc50_internal_sha256_duplicates": esc50_sha_dups,
        "quarantine_training_violations": quarantine_violations,
        "unfamiliar_training_violations": unfamiliar_train_violations,
        "biological_noise_augmentation_violations": bird_noise_aug_violations,
        "supplementary_species_forcing_violations": supplementary_species_leak,
        "soundscape_training_violations": soundscape_train_violations,
        "camera_trap_training_violations": camera_train_violations,
        "missing_licences_count": missing_licences,
        "all_splits_unassigned": bool((reg_df["split_status"] == "UNASSIGNED").all()),
        "phase3d_splits_assigned": phase3d_splits_done,
        "splits_valid": splits_ok,
        "known_species_in_registry": sorted(
            set(reg_df.loc[reg_df["species_code"].isin(known_ids), "species_code"].dropna())
        ),
        "unfamiliar_species_in_registry": sorted(
            set(reg_df.loc[reg_df["species_code"].isin(unfam_ids), "species_code"].dropna())
        ),
        "overall_integrity_pass": (
            len(missing_files) == 0
            and len(decode_errors) == 0
            and duplicate_obs_ids == 0
            and duplicate_local_paths == 0
            and quarantine_violations == 0
            and unfamiliar_train_violations == 0
            and bird_noise_aug_violations == 0
            and supplementary_species_leak == 0
            and soundscape_train_violations == 0
            and camera_train_violations == 0
            and missing_licences == 0
            and splits_ok
        ),
    }
    return result


def main() -> int:
    res = verify_phase3b_integrity(PROJECT_ROOT, decode_all=True)
    out = PROJECT_ROOT / "reports" / "phase3b_integrity_check.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0 if res["overall_integrity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
