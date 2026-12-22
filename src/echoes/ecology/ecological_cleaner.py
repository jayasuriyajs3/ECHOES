"""Ecological occurrence validation, deduplication, and iNaturalist overlap exclusion."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from echoes.ecology.gbif_client import RAW_OCCURRENCE_COLUMNS
from echoes.ingestion.birdclef import NILGIRIS_BOUNDS, WESTERN_GHATS_BOUNDS
from echoes.ingestion.taxonomy import normalize_scientific_binomial

# Generous bounding box for mainland & island India (lat 5.5..38.0, lon 67.5..98.0)
INDIA_VALIDATION_BOUNDS = {
    "lat_min": 5.5,
    "lat_max": 38.0,
    "lon_min": 67.5,
    "lon_max": 98.0,
}

SEVERE_GEOSPATIAL_ISSUES = {
    "ZERO_COORDINATE",
    "COORDINATE_OUT_OF_RANGE",
    "COORDINATE_INVALID",
    "COUNTRY_COORDINATE_MISMATCH",
    "COORDINATE_REPROJECTED_SUSPICIOUS",
}

INAT_OBS_ID_RE = re.compile(r"inaturalist\.org/observations/(\d+)")

MAX_COORDINATE_UNCERTAINTY_METERS = 50_000.0


def _is_in_bounds(lat: float, lon: float, bounds: dict[str, float]) -> bool:
    return (
        bounds["lat_min"] <= lat <= bounds["lat_max"]
        and bounds["lon_min"] <= lon <= bounds["lon_max"]
    )


def _extract_inat_obs_id_from_text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    match = INAT_OBS_ID_RE.search(text)
    if match:
        return match.group(1)
    if text.isdigit():
        return text
    return None


def load_inaturalist_overlap_index(image_manifest_csv: Path | None) -> dict[str, Any]:
    """Load observation IDs and URLs from downloaded iNaturalist images to block circular evaluation."""
    if image_manifest_csv is None or not Path(image_manifest_csv).exists():
        return {"observation_ids": set(), "observation_urls": set()}

    img_df = pd.read_csv(image_manifest_csv)
    obs_ids: set[str] = set()
    obs_urls: set[str] = set()

    if "observation_id" in img_df.columns:
        for val in img_df["observation_id"].dropna():
            s = str(val).strip()
            if s.endswith(".0"):
                s = s[:-2]
            if s:
                obs_ids.add(s)
    if "observation_url" in img_df.columns:
        for val in img_df["observation_url"].dropna():
            u = str(val).strip().rstrip("/").lower()
            if u:
                obs_urls.add(u)
                obs_match = _extract_inat_obs_id_from_text(u)
                if obs_match:
                    obs_ids.add(obs_match)

    return {"observation_ids": obs_ids, "observation_urls": obs_urls}


def _parse_bool_flag(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def clean_ecological_dataframe(
    raw_df: pd.DataFrame,
    taxonomy_map: dict[str, dict[str, Any]] | None = None,
    inat_overlap_index: dict[str, Any] | None = None,
    max_uncertainty_m: float = MAX_COORDINATE_UNCERTAINTY_METERS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate and clean raw GBIF occurrence records without modifying raw inputs.

    Returns:
        cleaned_df: Valid, deduplicated, non-overlapping records with quality flags.
        excluded_df: Excluded records with explicit exclusion_reasons.
        quality_report: Structured diagnostics and exclusion counts.
    """
    if raw_df.empty:
        empty = pd.DataFrame(columns=RAW_OCCURRENCE_COLUMNS)
        return empty.copy(), empty.copy(), {
            "total_raw_records": 0,
            "valid_records": 0,
            "excluded_records": 0,
            "exclusion_reason_counts": {},
            "missing_field_counts": {},
        }

    df = raw_df.copy()
    overlap_idx = inat_overlap_index or {"observation_ids": set(), "observation_urls": set()}
    obs_id_set: set[str] = overlap_idx.get("observation_ids", set())
    obs_url_set: set[str] = overlap_idx.get("observation_urls", set())

    seen_gbif_ids: set[str] = set()
    seen_underlying_keys: set[tuple[Any, ...]] = set()

    exclusion_reason_counts: dict[str, int] = {}
    soft_flag_counts: dict[str, int] = {}
    clean_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    def add_reason(reasons: list[str], key: str) -> None:
        reasons.append(key)
        exclusion_reason_counts[key] = exclusion_reason_counts.get(key, 0) + 1

    for _, row in df.iterrows():
        rec = row.to_dict()
        reasons: list[str] = []
        soft_flags: list[str] = []

        # 1. Duplicate GBIF occurrence ID
        gbif_id_raw = rec.get("gbif_occurrence_id")
        gbif_id_str = "" if pd.isna(gbif_id_raw) else str(gbif_id_raw).strip()
        if not gbif_id_str:
            add_reason(reasons, "missing_gbif_id")
        elif gbif_id_str in seen_gbif_ids:
            add_reason(reasons, "duplicate_gbif_id")
        else:
            seen_gbif_ids.add(gbif_id_str)

        # 2. Taxonomic mismatch check
        sp_code = str(rec.get("species_code") or "").strip()
        expected_sci = normalize_scientific_binomial(rec.get("scientific_name"))
        record_accepted_sci = normalize_scientific_binomial(rec.get("accepted_scientific_name"))
        record_raw_sci = normalize_scientific_binomial(rec.get("raw_scientific_name"))
        if taxonomy_map and sp_code in taxonomy_map:
            accepted_tax = taxonomy_map[sp_code]
            expected_accepted_key = accepted_tax.get("gbif_accepted_taxon_key")
            rec_acc_key = rec.get("accepted_taxon_key")
            if (
                expected_accepted_key is not None
                and pd.notna(rec_acc_key)
                and int(float(rec_acc_key)) != int(expected_accepted_key)
            ):
                add_reason(reasons, "taxonomic_mismatch")
        elif expected_sci and record_accepted_sci and expected_sci != record_accepted_sci:
            if record_raw_sci != expected_sci:
                add_reason(reasons, "taxonomic_mismatch")

        # 3. Occurrence status (exclude ABSENT)
        occ_status = str(rec.get("occurrence_status") or "").strip().upper()
        if occ_status == "ABSENT":
            add_reason(reasons, "absent_occurrence")

        # 4. Fossil or captive/cultivated exclusion
        basis = str(rec.get("basis_of_record") or "").strip().upper()
        is_captive = _parse_bool_flag(rec.get("captive_cultivated_flag"))
        if basis == "FOSSIL_SPECIMEN":
            add_reason(reasons, "fossil_specimen")
        if is_captive:
            add_reason(reasons, "captive_or_cultivated")

        # 5. Coordinate presence & validity
        lat_raw = rec.get("latitude")
        lon_raw = rec.get("longitude")
        has_coords = pd.notna(lat_raw) and pd.notna(lon_raw)
        lat_val: float | None = None
        lon_val: float | None = None
        if not has_coords:
            add_reason(reasons, "missing_coordinates")
        else:
            try:
                lat_val = float(lat_raw)
                lon_val = float(lon_raw)
            except (TypeError, ValueError):
                add_reason(reasons, "invalid_coordinates")
                lat_val = None
                lon_val = None

            if lat_val is not None and lon_val is not None:
                if (
                    not (-90.0 <= lat_val <= 90.0)
                    or not (-180.0 <= lon_val <= 180.0)
                    or (abs(lat_val) < 1e-9 and abs(lon_val) < 1e-9)
                ):
                    add_reason(reasons, "invalid_coordinates")
                else:
                    # Country-coordinate conflict check
                    country_code = str(rec.get("country_code") or "").strip().upper()
                    if country_code == "IN" and not _is_in_bounds(
                        lat_val, lon_val, INDIA_VALIDATION_BOUNDS
                    ):
                        add_reason(reasons, "country_coordinate_conflict")
                    elif country_code and country_code != "IN":
                        add_reason(reasons, "non_india_country_code")

        # 6. Coordinate uncertainty
        unc_raw = rec.get("coordinate_uncertainty")
        if pd.isna(unc_raw):
            soft_flags.append("missing_coordinate_uncertainty")
        else:
            try:
                unc_val = float(unc_raw)
                if unc_val < 0:
                    add_reason(reasons, "invalid_coordinate_uncertainty")
                elif unc_val > max_uncertainty_m:
                    add_reason(reasons, "excessive_coordinate_uncertainty")
            except (TypeError, ValueError):
                soft_flags.append("unparseable_coordinate_uncertainty")

        # 7. GBIF geospatial / quality issue flags
        issues_raw = rec.get("data_quality_issues")
        issues_set: set[str] = set()
        if pd.notna(issues_raw) and str(issues_raw).strip():
            issues_set = {tok.strip().upper() for tok in str(issues_raw).split(";") if tok.strip()}
        if issues_set & SEVERE_GEOSPATIAL_ISSUES:
            add_reason(reasons, "geospatial_issue_flag")

        # 8. Observation date / month completeness (soft flags; exclude only if no usable date or keep flagged)
        obs_date_missing = pd.isna(rec.get("observation_date")) or not str(rec.get("observation_date")).strip()
        month_raw = rec.get("month")
        month_missing = pd.isna(month_raw)
        if obs_date_missing:
            soft_flags.append("missing_observation_date")
        if month_missing:
            soft_flags.append("missing_month")

        if pd.isna(rec.get("elevation")):
            soft_flags.append("missing_elevation")
        if pd.isna(rec.get("habitat")) or not str(rec.get("habitat")).strip():
            soft_flags.append("missing_habitat")

        # 9. iNaturalist downloaded image overlap check (prevents circular validation)
        overlap_hit = False
        for field in ("references_url", "original_occurrence_identifier", "catalog_number"):
            val = rec.get(field)
            if pd.isna(val):
                continue
            val_str = str(val).strip()
            if val_str.rstrip("/").lower() in obs_url_set:
                overlap_hit = True
                break
            obs_id = _extract_inat_obs_id_from_text(val_str)
            if obs_id and obs_id in obs_id_set:
                overlap_hit = True
                break
        if overlap_hit:
            add_reason(reasons, "inaturalist_image_overlap")

        # 10. Duplicate underlying observation (species + date + rounded coordinates)
        if not reasons and lat_val is not None and lon_val is not None:
            date_key = (
                str(rec.get("observation_date")).strip()[:10]
                if not obs_date_missing
                else f"{rec.get('year')}-{rec.get('month')}"
            )
            underlying_key = (
                sp_code,
                date_key,
                round(lat_val, 4),
                round(lon_val, 4),
            )
            if underlying_key in seen_underlying_keys:
                add_reason(reasons, "duplicate_underlying_observation")
            else:
                seen_underlying_keys.add(underlying_key)

        for sf in soft_flags:
            soft_flag_counts[sf] = soft_flag_counts.get(sf, 0) + 1

        rec["quality_flags"] = ";".join(soft_flags) if soft_flags else None
        rec["exclusion_reasons"] = ";".join(reasons) if reasons else None
        rec["is_within_western_ghats_bbox"] = (
            bool(lat_val is not None and lon_val is not None and _is_in_bounds(lat_val, lon_val, WESTERN_GHATS_BOUNDS))
        )
        rec["is_within_nilgiris_bbox"] = (
            bool(lat_val is not None and lon_val is not None and _is_in_bounds(lat_val, lon_val, NILGIRIS_BOUNDS))
        )

        if reasons:
            rec["validation_status"] = "EXCLUDED"
            excluded_rows.append(rec)
        else:
            rec["validation_status"] = "VALID"
            clean_rows.append(rec)

    cleaned_df = pd.DataFrame(clean_rows)
    excluded_df = pd.DataFrame(excluded_rows)

    missing_fields_raw = {
        col: int(df[col].isna().sum())
        for col in ("latitude", "longitude", "observation_date", "month", "year", "elevation", "habitat", "coordinate_uncertainty")
        if col in df.columns
    }
    missing_fields_clean = {
        col: int(cleaned_df[col].isna().sum()) if not cleaned_df.empty and col in cleaned_df.columns else 0
        for col in ("latitude", "longitude", "observation_date", "month", "year", "elevation", "habitat", "coordinate_uncertainty")
    }

    per_species_quality: dict[str, dict[str, int]] = {}
    if "species_code" in df.columns:
        for sp_code, grp in df.groupby("species_code"):
            sp_str = str(sp_code)
            valid_n = int((cleaned_df["species_code"] == sp_str).sum()) if not cleaned_df.empty else 0
            excl_n = int((excluded_df["species_code"] == sp_str).sum()) if not excluded_df.empty else 0
            inat_ov = (
                int(
                    excluded_df[excluded_df["species_code"] == sp_str]["exclusion_reasons"]
                    .fillna("")
                    .str.contains("inaturalist_image_overlap")
                    .sum()
                )
                if not excluded_df.empty
                else 0
            )
            per_species_quality[sp_str] = {
                "raw_records": int(len(grp)),
                "valid_records": valid_n,
                "excluded_records": excl_n,
                "inaturalist_overlap_excluded": inat_ov,
            }

    quality_report = {
        "total_raw_records": int(len(df)),
        "valid_records": int(len(cleaned_df)),
        "excluded_records": int(len(excluded_df)),
        "retention_rate": round(len(cleaned_df) / len(df), 4) if len(df) else 0.0,
        "exclusion_reason_counts": dict(sorted(exclusion_reason_counts.items())),
        "soft_flag_counts_all_records": dict(sorted(soft_flag_counts.items())),
        "missing_fields_raw": missing_fields_raw,
        "missing_fields_cleaned": missing_fields_clean,
        "per_species": per_species_quality,
    }
    return cleaned_df, excluded_df, quality_report
