"""Audio download manifest generation with secondary-label leakage quarantine."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd
import yaml

from echoes.ingestion.birdclef import parse_secondary_labels

XC_ID_RE = re.compile(r"(XC\d+)", re.IGNORECASE)


def extract_source_identifier(filename: Any, url: Any) -> str:
    """Extract a canonical source identifier (e.g., XC123456) from filename or URL."""
    for candidate in (filename, url):
        if candidate is None or (isinstance(candidate, float) and pd.isna(candidate)):
            continue
        text = str(candidate).strip()
        m = XC_ID_RE.search(text)
        if m:
            return m.group(1).upper()
        if "xeno-canto.org/" in text:
            tail = text.rstrip("/").split("/")[-1]
            if tail.isdigit():
                return f"XC{tail}"
    return ""


def build_audio_download_manifest(
    train_metadata_csv: Path,
    species_yaml_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the selective BirdCLEF 2024 audio download manifest for selected species.

    Quarantines any known-species recording whose secondary_labels include any
    held-out unfamiliar species code, and flags duplicate source IDs / URLs.
    """
    species_cfg = yaml.safe_load(species_yaml_path.read_text(encoding="utf-8"))
    known_ids = set(species_cfg.get("known_species_ids", []))
    unfamiliar_ids = set(species_cfg.get("holdout_unfamiliar_species_ids", []))
    selected_ids = known_ids | unfamiliar_ids

    if not selected_ids:
        raise ValueError(f"No selected species found in {species_yaml_path}")

    df = pd.read_csv(train_metadata_csv, low_memory=False)
    df["primary_label_clean"] = df["primary_label"].fillna("").astype(str).str.strip()
    selected_df = df[df["primary_label_clean"].isin(selected_ids)].copy()

    selected_df["parsed_secondary"] = selected_df["secondary_labels"].map(parse_secondary_labels)
    selected_df["source_identifier"] = [
        extract_source_identifier(fn, url)
        for fn, url in zip(selected_df["filename"], selected_df["url"])
    ]

    # Flag duplicate source identifiers and canonicalized URLs across selected recordings
    src_counts = selected_df["source_identifier"].value_counts()
    canon_urls = (
        selected_df["url"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.replace("://www.xeno-canto.org/", "://xeno-canto.org/", regex=False)
    )
    selected_df["canonical_url"] = canon_urls
    url_counts = canon_urls.value_counts()

    rows: list[dict[str, Any]] = []
    quarantined_count = 0
    known_count = 0
    unfamiliar_count = 0

    for _, r in selected_df.iterrows():
        sp_code = r["primary_label_clean"]
        orig_fn = str(r["filename"]).strip()
        basename = Path(orig_fn).name
        sec_list = r["parsed_secondary"]

        if sp_code in known_ids:
            role = "KNOWN"
            known_count += 1
            unfam_overlap = sorted(set(sec_list) & unfamiliar_ids)
        else:
            role = "UNFAMILIAR"
            unfamiliar_count += 1
            unfam_overlap = []

        if unfam_overlap:
            quarantine_status = "QUARANTINED"
            quarantine_reason = f"secondary_label_unfamiliar_overlap:{','.join(unfam_overlap)}"
            clean_known_eligible = False
            target_subdir = f"datasets/raw/audio/quarantine/{sp_code}/{basename}"
            quarantined_count += 1
        elif role == "KNOWN":
            quarantine_status = "CLEAN"
            quarantine_reason = ""
            clean_known_eligible = True
            target_subdir = f"datasets/raw/audio/known/{sp_code}/{basename}"
        else:
            quarantine_status = "CLEAN"
            quarantine_reason = ""
            clean_known_eligible = False
            target_subdir = f"datasets/raw/audio/unfamiliar/{sp_code}/{basename}"

        src_id = r["source_identifier"]
        rec_url = str(r["url"]) if pd.notna(r["url"]) else ""
        canon_url = str(r["canonical_url"])
        dup_src = bool(src_id and src_counts.get(src_id, 0) > 1)
        dup_url = bool(canon_url and url_counts.get(canon_url, 0) > 1)

        rows.append(
            {
                "primary_label": sp_code,
                "secondary_labels": str(r["secondary_labels"]),
                "secondary_label_list": ",".join(sec_list),
                "scientific_name": str(r["scientific_name"]) if pd.notna(r["scientific_name"]) else "",
                "common_name": str(r["common_name"]) if pd.notna(r["common_name"]) else "",
                "original_filename": orig_fn,
                "kaggle_file_path": f"train_audio/{orig_fn}",
                "target_local_path": target_subdir,
                "recording_author": str(r["author"]) if pd.notna(r["author"]) else "",
                "latitude": float(r["latitude"]) if pd.notna(r["latitude"]) else None,
                "longitude": float(r["longitude"]) if pd.notna(r["longitude"]) else None,
                "quality_rating": float(r["rating"]) if pd.notna(r["rating"]) else None,
                "recording_url": rec_url,
                "license": str(r["license"]) if pd.notna(r["license"]) else "",
                "source_identifier": src_id,
                "observation_role": role,
                "quarantine_status": quarantine_status,
                "quarantine_reason": quarantine_reason,
                "clean_known_eligible": clean_known_eligible,
                "duplicate_source_id": dup_src,
                "duplicate_url": dup_url,
            }
        )

    manifest_df = pd.DataFrame(rows).sort_values(
        by=["observation_role", "primary_label", "source_identifier", "original_filename"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    summary = {
        "total_selected_recordings": int(len(manifest_df)),
        "known_recordings": known_count,
        "unfamiliar_recordings": unfamiliar_count,
        "quarantined_recordings": quarantined_count,
        "clean_known_eligible_recordings": int(manifest_df["clean_known_eligible"].sum()),
        "duplicate_source_ids": int(manifest_df["duplicate_source_id"].sum()),
        "duplicate_urls": int(manifest_df["duplicate_url"].sum()),
    }
    return manifest_df, summary
