"""Unified ECHOES dataset registry builder supporting Phase 3A + Phase 3B sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def build_unified_dataset_registry(
    audio_status_csv: Path | None,
    image_manifest_csv: Path | None,
    project_root: Path,
    audio_manifest_csv: Path | None = None,
    esc50_manifest_csv: Path | None = None,
    soundscape_manifest_csv: Path | None = None,
    camera_trap_manifest_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build datasets/metadata/dataset_registry.csv across primary and supplementary media.

    Every row corresponds to a real validated media file on disk.
    Split status remains UNASSIGNED.
    """
    records: list[dict[str, Any]] = []

    # 1. Phase 3A BirdCLEF Audio
    if audio_status_csv is not None and audio_status_csv.is_file():
        adf = pd.read_csv(audio_status_csv, low_memory=False)
        for idx, r in adf.iterrows():
            local_rel = str(r.get("local_path") or "").strip()
            if r.get("validation_status") != "VALID" or not local_rel:
                continue
            local_abs = project_root / local_rel
            if not local_abs.is_file():
                continue

            src_id = str(r.get("source_identifier") or "").strip()
            sp = str(r.get("primary_label") or "").strip()
            role = str(r.get("observation_role") or "").strip()
            q_status = str(r.get("quarantine_status") or "CLEAN").strip()
            q_reason = (
                str(r.get("quarantine_reason") or "").strip()
                if pd.notna(r.get("quarantine_reason"))
                else ""
            )
            obs_role = "QUARANTINED" if q_status == "QUARANTINED" else role
            if obs_role == "QUARANTINED":
                purpose = "QUARANTINE"
                train_ok, eval_ok = False, False
                ann_conf = "verified_with_quarantine_flag"
            elif obs_role == "KNOWN":
                purpose = "SPECIES_RECOGNITION"
                train_ok, eval_ok = True, True
                ann_conf = "verified_ground_truth"
            else:
                purpose = "UNFAMILIAR_EVALUATION"
                train_ok, eval_ok = False, True
                ann_conf = "verified_ground_truth"

            author = str(r.get("recording_author") or "") if pd.notna(r.get("recording_author")) else ""
            group_key = f"xc_{src_id}" if src_id else f"bc_author_{author}"

            records.append(
                {
                    "observation_id": f"aud_{sp}_{src_id or idx}",
                    "source": "BirdCLEF-2024",
                    "dataset_source": "BirdCLEF-2024",
                    "dataset_purpose": purpose,
                    "modality": "audio",
                    "media_type": "audio",
                    "species_code": sp,
                    "scientific_name": str(r.get("scientific_name") or ""),
                    "common_name": str(r.get("common_name") or ""),
                    "observation_role": obs_role,
                    "training_eligible": train_ok,
                    "evaluation_eligible": eval_ok,
                    "augmentation_eligible": False,
                    "annotation_type": "single_species_label",
                    "annotation_confidence": ann_conf,
                    "source_group_id": group_key,
                    "original_filename": str(r.get("original_filename") or ""),
                    "source_identifier": src_id,
                    "local_path": local_rel,
                    "contributor": author,
                    "licence": str(r.get("license") or "") if pd.notna(r.get("license")) else "",
                    "latitude": float(r["latitude"]) if pd.notna(r.get("latitude")) else None,
                    "longitude": float(r["longitude"]) if pd.notna(r.get("longitude")) else None,
                    "observation_date": None,
                    "quality_rating": float(r["quality_rating"]) if pd.notna(r.get("quality_rating")) else None,
                    "duration_sec": float(r["duration_sec"]) if pd.notna(r.get("duration_sec")) else None,
                    "sample_rate": int(r["sample_rate"]) if pd.notna(r.get("sample_rate")) else None,
                    "width": None,
                    "height": None,
                    "file_size_bytes": int(r["file_size_bytes"]) if pd.notna(r.get("file_size_bytes")) else int(local_abs.stat().st_size),
                    "sha256": str(r.get("sha256") or ""),
                    "validation_status": "VALID",
                    "quarantine_reason": q_reason if q_reason else None,
                    "split_status": "UNASSIGNED",
                }
            )

    common_name_map: dict[str, str] = {}
    if audio_manifest_csv is not None and audio_manifest_csv.is_file():
        am_df = pd.read_csv(audio_manifest_csv, low_memory=False)
        for sp, com in zip(am_df["primary_label"], am_df["common_name"]):
            if pd.notna(sp) and pd.notna(com):
                common_name_map[str(sp).strip()] = str(com).strip()

    # 2. Phase 3A iNaturalist Images
    if image_manifest_csv is not None and image_manifest_csv.is_file():
        idf = pd.read_csv(image_manifest_csv, low_memory=False)
        for _, r in idf.iterrows():
            local_rel = str(r.get("local_path") or "").strip()
            if r.get("validation_status") != "VALID" or not local_rel:
                continue
            local_abs = project_root / local_rel
            if not local_abs.is_file():
                continue

            sp = str(r.get("species_code") or "").strip()
            obs_id_num = int(r["observation_id"])
            photo_id_num = int(r["photo_id"])
            role = str(r.get("observation_role") or "").strip()
            is_known = role == "KNOWN"

            records.append(
                {
                    "observation_id": f"img_{sp}_{obs_id_num}_{photo_id_num}",
                    "source": "iNaturalist",
                    "dataset_source": "iNaturalist",
                    "dataset_purpose": "SPECIES_RECOGNITION" if is_known else "UNFAMILIAR_EVALUATION",
                    "modality": "image",
                    "media_type": "image",
                    "species_code": sp,
                    "scientific_name": str(r.get("scientific_name") or ""),
                    "common_name": common_name_map.get(sp, ""),
                    "observation_role": role,
                    "training_eligible": is_known,
                    "evaluation_eligible": True,
                    "augmentation_eligible": False,
                    "annotation_type": "research_grade_photo_label",
                    "annotation_confidence": "verified_ground_truth",
                    "source_group_id": f"inat_obs_{obs_id_num}_user_{r.get('contributor_id', '')}",
                    "original_filename": Path(local_rel).name,
                    "source_identifier": f"obs_{obs_id_num}_photo_{photo_id_num}",
                    "local_path": local_rel,
                    "contributor": str(r.get("photographer") or "") if pd.notna(r.get("photographer")) else "",
                    "licence": str(r.get("photo_license") or "") if pd.notna(r.get("photo_license")) else "",
                    "latitude": float(r["latitude"]) if pd.notna(r.get("latitude")) else None,
                    "longitude": float(r["longitude"]) if pd.notna(r.get("longitude")) else None,
                    "observation_date": str(r["observation_date"]) if pd.notna(r.get("observation_date")) and str(r["observation_date"]).strip() else None,
                    "quality_rating": None,
                    "duration_sec": None,
                    "sample_rate": None,
                    "width": int(r["width"]) if pd.notna(r.get("width")) else None,
                    "height": int(r["height"]) if pd.notna(r.get("height")) else None,
                    "file_size_bytes": int(r["file_size_bytes"]) if pd.notna(r.get("file_size_bytes")) else int(local_abs.stat().st_size),
                    "sha256": str(r.get("sha256") or ""),
                    "validation_status": "VALID",
                    "quarantine_reason": None,
                    "split_status": "UNASSIGNED",
                }
            )

    # 3. Phase 3B ESC-50 Environmental Noise
    if esc50_manifest_csv is not None and esc50_manifest_csv.is_file():
        edf = pd.read_csv(esc50_manifest_csv, low_memory=False)
        for _, r in edf.iterrows():
            local_rel = str(r.get("local_path") or "").strip()
            if r.get("validation_status") != "VALID" or not local_rel:
                continue
            local_abs = project_root / local_rel
            if not local_abs.is_file():
                continue

            fn = str(r.get("filename") or "").strip()
            noise_grp = str(r.get("echoes_noise_group") or "OTHER").strip()
            aug_ok = bool(r.get("noise_augmentation_eligible", False))
            eval_ok = bool(r.get("environmental_eval_eligible", False))
            purpose = "NOISE_AUGMENTATION" if aug_ok else "ENVIRONMENTAL_NOISE"

            records.append(
                {
                    "observation_id": f"esc50_{Path(fn).stem}",
                    "source": "ESC-50",
                    "dataset_source": "ESC-50",
                    "dataset_purpose": purpose,
                    "modality": "audio",
                    "media_type": "audio",
                    "species_code": None,
                    "scientific_name": None,
                    "common_name": str(r.get("category") or ""),
                    "observation_role": noise_grp,
                    "training_eligible": aug_ok,
                    "evaluation_eligible": eval_ok,
                    "augmentation_eligible": aug_ok,
                    "annotation_type": "esc50_category",
                    "annotation_confidence": "verified_ground_truth",
                    "source_group_id": str(r.get("source_group_id") or ""),
                    "original_filename": fn,
                    "source_identifier": str(r.get("src_file") or ""),
                    "local_path": local_rel,
                    "contributor": None,
                    "licence": str(r.get("licence") or ""),
                    "latitude": None,
                    "longitude": None,
                    "observation_date": None,
                    "quality_rating": None,
                    "duration_sec": float(r["duration_sec"]) if pd.notna(r.get("duration_sec")) else None,
                    "sample_rate": int(r["sample_rate"]) if pd.notna(r.get("sample_rate")) else None,
                    "width": None,
                    "height": None,
                    "file_size_bytes": int(r["file_size_bytes"]) if pd.notna(r.get("file_size_bytes")) else int(local_abs.stat().st_size),
                    "sha256": str(r.get("sha256") or ""),
                    "validation_status": "VALID",
                    "quarantine_reason": "bird_related_excluded_from_noise_pool" if bool(r.get("is_bird_related", False)) else None,
                    "split_status": "UNASSIGNED",
                }
            )

    # 4. Phase 3B Western Ghats Soundscapes (downloaded VALID subset only)
    if soundscape_manifest_csv is not None and soundscape_manifest_csv.is_file():
        sdf = pd.read_csv(soundscape_manifest_csv, low_memory=False)
        for _, r in sdf.iterrows():
            local_rel = str(r.get("local_path") or "").strip()
            if r.get("validation_status") != "VALID" or not local_rel:
                continue
            local_abs = project_root / local_rel
            if not local_abs.is_file():
                continue

            fn = str(r.get("filename") or "").strip()
            site_id = str(r.get("site_id") or "").strip()
            records.append(
                {
                    "observation_id": f"wgss_{Path(fn).stem}",
                    "source": "Zenodo-WG-Soundscapes-16881041",
                    "dataset_source": "Zenodo-WG-Soundscapes-16881041",
                    "dataset_purpose": "SOUNDSCAPE_EVALUATION",
                    "modality": "audio",
                    "media_type": "audio",
                    "species_code": None,
                    "scientific_name": None,
                    "common_name": None,
                    "observation_role": "SOUNDSCAPE",
                    "training_eligible": False,
                    "evaluation_eligible": True,
                    "augmentation_eligible": False,
                    "annotation_type": "soundscape_temporal_bbox",
                    "annotation_confidence": "verified_ground_truth",
                    "source_group_id": f"wgss_{site_id}",
                    "original_filename": fn,
                    "source_identifier": Path(fn).stem,
                    "local_path": local_rel,
                    "contributor": "Ramesh et al. (Zenodo 16881041)",
                    "licence": "CC BY 4.0",
                    "latitude": 10.3,
                    "longitude": 77.2,
                    "observation_date": str(r.get("recording_date") or "") or None,
                    "quality_rating": None,
                    "duration_sec": float(r["duration_sec"]) if pd.notna(r.get("duration_sec")) else None,
                    "sample_rate": int(r["sample_rate"]) if pd.notna(r.get("sample_rate")) else None,
                    "width": None,
                    "height": None,
                    "file_size_bytes": int(r["file_size_bytes"]) if pd.notna(r.get("file_size_bytes")) else int(local_abs.stat().st_size),
                    "sha256": str(r.get("sha256") or ""),
                    "validation_status": "VALID",
                    "quarantine_reason": "reserved_independent_soundscape_evaluation",
                    "split_status": "UNASSIGNED",
                }
            )

    # 5. Phase 3B LILA Caltech Camera Traps (downloaded VALID subset only)
    if camera_trap_manifest_csv is not None and camera_trap_manifest_csv.is_file():
        cdf = pd.read_csv(camera_trap_manifest_csv, low_memory=False)
        for _, r in cdf.iterrows():
            local_rel = str(r.get("local_path") or "").strip()
            if r.get("validation_status") != "VALID" or not local_rel:
                continue
            local_abs = project_root / local_rel
            if not local_abs.is_file():
                continue

            img_id = str(r.get("image_id") or "").strip()
            bucket = str(r.get("scenario_bucket") or "").strip()
            records.append(
                {
                    "observation_id": f"cam_{img_id}",
                    "source": "LILA-CaltechCameraTraps",
                    "dataset_source": "LILA-CaltechCameraTraps",
                    "dataset_purpose": "CAMERA_TRAP_EVALUATION",
                    "modality": "image",
                    "media_type": "image",
                    "species_code": None,
                    "scientific_name": None,
                    "common_name": str(r.get("categories") or ""),
                    "observation_role": bucket,
                    "training_eligible": False,
                    "evaluation_eligible": True,
                    "augmentation_eligible": False,
                    "annotation_type": str(r.get("annotation_type") or "ground_truth_bbox"),
                    "annotation_confidence": str(r.get("annotation_confidence") or "verified_ground_truth"),
                    "source_group_id": f"cct_loc{r.get('location', '')}_seq{r.get('seq_id', '')}",
                    "original_filename": str(r.get("file_name") or ""),
                    "source_identifier": img_id,
                    "local_path": local_rel,
                    "contributor": str(r.get("rights_holder") or "") if pd.notna(r.get("rights_holder")) else "",
                    "licence": str(r.get("licence") or ""),
                    "latitude": None,
                    "longitude": None,
                    "observation_date": str(r.get("date_captured") or "") or None,
                    "quality_rating": None,
                    "duration_sec": None,
                    "sample_rate": None,
                    "width": int(r["width"]) if pd.notna(r.get("width")) else None,
                    "height": int(r["height"]) if pd.notna(r.get("height")) else None,
                    "file_size_bytes": int(r["file_size_bytes"]) if pd.notna(r.get("file_size_bytes")) else int(local_abs.stat().st_size),
                    "sha256": str(r.get("sha256") or ""),
                    "validation_status": "VALID",
                    "quarantine_reason": "supplementary_camera_trap_eval_not_indian_bird_training",
                    "split_status": "UNASSIGNED",
                }
            )

    reg_df = pd.DataFrame(records)
    if not reg_df.empty:
        reg_df = reg_df.sort_values(
            by=["dataset_source", "dataset_purpose", "modality", "observation_id"]
        ).reset_index(drop=True)

    summary = {
        "total_records": int(len(reg_df)),
        "by_dataset_source": {str(k): int(v) for k, v in reg_df["dataset_source"].value_counts().items()} if not reg_df.empty else {},
        "by_dataset_purpose": {str(k): int(v) for k, v in reg_df["dataset_purpose"].value_counts().items()} if not reg_df.empty else {},
        "by_modality": {str(k): int(v) for k, v in reg_df["modality"].value_counts().items()} if not reg_df.empty else {},
        "by_observation_role": {str(k): int(v) for k, v in reg_df["observation_role"].value_counts().items()} if not reg_df.empty else {},
        "training_eligible_count": int(reg_df["training_eligible"].sum()) if not reg_df.empty else 0,
        "evaluation_eligible_count": int(reg_df["evaluation_eligible"].sum()) if not reg_df.empty else 0,
        "augmentation_eligible_count": int(reg_df["augmentation_eligible"].sum()) if not reg_df.empty else 0,
        "unique_selected_species": int(reg_df["species_code"].dropna().nunique()) if not reg_df.empty else 0,
        "total_storage_bytes": int(reg_df["file_size_bytes"].sum()) if not reg_df.empty else 0,
    }
    return reg_df, summary
