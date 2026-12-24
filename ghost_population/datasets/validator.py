"""Schema, integrity, quality, and partition audit utilities for Phase 14A."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ghost_population.datasets.schema import TABLE_SCHEMAS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_score_raw(val: Any) -> float:
    """Parse raw model_score strings including trailing '%' format; returns NaN if invalid."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return float("nan")
    if s.endswith("%"):
        try:
            return float(s[:-1].strip()) / 100.0
        except ValueError:
            return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def validate_table_schemas(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Verify presence and exact columns of every expected challenge table."""
    results: list[dict[str, Any]] = []
    for name, spec in TABLE_SCHEMAS.items():
        df = tables.get(name)
        if df is None:
            results.append({"table": name, "present": False, "missing_columns": list(spec.required_columns), "ok": False})
            continue
        missing = [c for c in spec.required_columns if c not in df.columns]
        extra = [c for c in df.columns if c not in spec.required_columns]
        results.append(
            {
                "table": name,
                "present": True,
                "row_count": int(len(df)),
                "column_count": int(len(df.columns)),
                "missing_columns": missing,
                "extra_columns": extra,
                "ok": len(missing) == 0,
            }
        )
    return results


def build_file_inventory(raw_dir: Path, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Inventory all files inside datasets/ghost_challenge with byte sizes and checksums."""
    rows: list[dict[str, Any]] = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file():
            continue
        stem = p.stem
        df = tables.get(stem)
        rows.append(
            {
                "relative_path": str(p.relative_to(raw_dir)).replace("\\", "/"),
                "extension": p.suffix.lower(),
                "size_bytes": int(p.stat().st_size),
                "size_kb": round(p.stat().st_size / 1024.0, 2),
                "sha256": _sha256_file(p),
                "row_count": int(len(df)) if df is not None else None,
                "column_count": int(len(df.columns)) if df is not None else None,
                "partition_role": (
                    "CAL_LABELS_ONLY"
                    if stem == "reference_occupancy"
                    else "STATIC_SHARED"
                    if stem in {"sites", "species"}
                    else "CAL_AND_BLIND"
                ),
            }
        )
    return pd.DataFrame(rows)


def audit_all_anomalies(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Perform exhaustive forensic data-quality and partition audit over raw tables."""
    sites = tables["sites"].copy()
    species = tables["species"].copy()
    hab = tables["habitat_by_wave"].copy()
    surv = tables["surveys"].copy()
    det = tables["detector_outputs"].copy()
    ref = tables["reference_occupancy"].copy()

    cal_sites = sorted(ref["site_id"].astype(str).str.strip().str.upper().unique().tolist())
    all_sites = sorted(sites["site_id"].astype(str).str.strip().str.upper().unique().tolist())
    blind_sites = [s for s in all_sites if s not in set(cal_sites)]

    # Habitat formatting & range checks
    hab_site_norm = hab["site_id"].astype(str).str.strip().str.upper()
    hab_wave_norm = hab["wave"].astype(str).str.strip().str.upper()
    hab_wave_bad_fmt = int((hab["wave"].astype(str) != hab_wave_norm).sum())
    hab_exact_dups = int(hab.duplicated().sum())
    hab_norm_key_dups = int(pd.DataFrame({"s": hab_site_norm, "w": hab_wave_norm}).duplicated().sum())
    hab_oob: dict[str, int] = {}
    hab_nulls: dict[str, int] = {k: int(v) for k, v in hab.isna().sum().to_dict().items()}
    for c in ("canopy_fraction", "fragmentation", "disturbance_index", "water_availability"):
        hab_oob[c] = int(((hab[c] < 0.0) | (hab[c] > 1.0)).sum())

    # Survey formatting & range checks
    surv_id_norm = surv["survey_id"].astype(str).str.strip().str.upper()
    surv_wave_norm = surv["wave"].astype(str).str.strip().str.upper()
    surv_mod_norm = surv["modality"].astype(str).str.strip().str.lower()
    surv_fw_norm = surv["firmware"].astype(str).str.strip().str.upper()
    surv_tod_norm = surv["time_of_day"].astype(str).str.strip().str.lower()
    surv_exact_dups = int(surv.duplicated().sum())
    surv_norm_key_dups = int(surv_id_norm.duplicated().sum())
    surv_nulls: dict[str, int] = {k: int(v) for k, v in surv.isna().sum().to_dict().items()}
    surv_oob = {
        "active_minutes_negative": int((surv["active_minutes"] < 0).sum()),
        "active_minutes_exceeds_scheduled": int((surv["active_minutes"] > surv["scheduled_minutes"]).sum()),
        "active_minutes_zero": int((surv["active_minutes"] == 0).sum()),
        "noise_index_oob": int(((surv["noise_index"] < 0.0) | (surv["noise_index"] > 1.0)).sum()),
        "obstruction_index_oob": int(((surv["obstruction_index"] < 0.0) | (surv["obstruction_index"] > 1.0)).sum()),
        "rain_index_oob": int(((surv["rain_index"] < 0.0) | (surv["rain_index"] > 1.0)).sum()),
    }

    # Detector formatting & range checks
    det_sid_norm = det["survey_id"].astype(str).str.strip().str.upper()
    det_sp_norm = det["species_id"].astype(str).str.strip().str.upper()
    det_rep_raw = det["reported_detection"].astype(str).where(det["reported_detection"].notna(), None)
    det_rep_str_bool = int(det["reported_detection"].dropna().str.strip().str.lower().isin({"true", "false"}).sum())
    det_score_pct = int(det["model_score"].dropna().astype(str).str.strip().str.endswith("%").sum())
    det_score_num = det["model_score"].map(parse_score_raw)
    det_ec_num = pd.to_numeric(det["event_count"], errors="coerce")
    det_exact_dups = int(det.duplicated().sum())
    det_norm_key_dups = int(pd.DataFrame({"sid": det_sid_norm, "sp": det_sp_norm}).duplicated().sum())
    det_raw_orphan_sids = int((~det["survey_id"].isin(set(surv["survey_id"]))).sum())
    det_clean_orphan_sids = int((~det_sid_norm.isin(set(surv_id_norm))).sum())

    # CAL target summaries
    cal_merged = ref.merge(sites, on="site_id", how="left")
    cal_occ_by_region_wave = (
        cal_merged.groupby(["region", "wave"])["occupied"].mean().unstack().round(4).to_dict()
    )
    cal_occ_by_species = ref.groupby("species_id")["occupied"].mean().round(4).to_dict()

    return {
        "schema_checks": validate_table_schemas(tables),
        "partitions": {
            "total_sites": len(all_sites),
            "cal_sites_count": len(cal_sites),
            "blind_sites_count": len(blind_sites),
            "regions_cal": sites[sites["site_id"].isin(cal_sites)]["region"].value_counts().to_dict(),
            "regions_blind": sites[sites["site_id"].isin(blind_sites)]["region"].value_counts().to_dict(),
            "audit_cost_total": int(sites["audit_cost"].sum()),
            "audit_cost_cal": int(sites[sites["site_id"].isin(cal_sites)]["audit_cost"].sum()),
            "audit_cost_blind": int(sites[sites["site_id"].isin(blind_sites)]["audit_cost"].sum()),
            "waves": sorted(hab_wave_norm.unique().tolist()),
            "species_count": int(len(species)),
        },
        "anomalies": {
            "habitat_by_wave": {
                "raw_rows": int(len(hab)),
                "exact_duplicates": hab_exact_dups,
                "normalized_key_duplicates": hab_norm_key_dups,
                "wave_whitespace_or_case_issues": hab_wave_bad_fmt,
                "out_of_unit_bounds": hab_oob,
                "missing_values": hab_nulls,
            },
            "surveys": {
                "raw_rows": int(len(surv)),
                "exact_duplicates": surv_exact_dups,
                "normalized_key_duplicates": surv_norm_key_dups,
                "wave_format_issues": int((surv["wave"].astype(str) != surv_wave_norm).sum()),
                "modality_format_issues": int((surv["modality"].astype(str) != surv_mod_norm).sum()),
                "firmware_format_issues": int((surv["firmware"].astype(str) != surv_fw_norm).sum()),
                "time_of_day_format_issues": int((surv["time_of_day"].astype(str) != surv_tod_norm).sum()),
                "out_of_bounds_and_zero_effort": surv_oob,
                "missing_values": surv_nulls,
            },
            "detector_outputs": {
                "raw_rows": int(len(det)),
                "exact_duplicates": det_exact_dups,
                "normalized_key_duplicates": det_norm_key_dups,
                "survey_id_raw_mismatch_count": det_raw_orphan_sids,
                "survey_id_normalized_orphan_count": det_clean_orphan_sids,
                "species_id_format_issues": int((det["species_id"].astype(str) != det_sp_norm).sum()),
                "reported_detection_boolean_strings": det_rep_str_bool,
                "model_score_percentage_strings": det_score_pct,
                "model_score_oob": int(((det_score_num < 0.0) | (det_score_num > 1.0)).sum()),
                "event_count_negative": int((det_ec_num < 0.0).sum()),
                "missing_values": {
                    "reported_detection": int(det["reported_detection"].isna().sum()),
                    "model_score": int(det["model_score"].isna().sum()),
                    "event_count": int(det["event_count"].isna().sum()),
                },
            },
        },
        "cal_ground_truth_summary": {
            "total_rows": int(len(ref)),
            "overall_occupancy_rate": round(float(ref["occupied"].mean()), 4),
            "occupancy_by_region_wave": cal_occ_by_region_wave,
            "occupancy_by_species": cal_occ_by_species,
        },
        "leakage_risks": [
            "Blind evaluation sites (60 sites) have zero labels in reference_occupancy.csv; any cross-validation fitting (scalers, firmware likelihoods, HMM transitions, calibrators, stackers) MUST split strictly by site_id across CAL sites only.",
            "Duplicate survey_id and (survey_id, species_id) rows must be canonicalized and deduplicated BEFORE split or likelihood summation so replicated dirty rows do not double-count evidence.",
            "site_id numbering or region-level firmware rollout (100% F2 in SOUTH in W2–W3) must NOT be exploited as shortcut target leakage; predictions must estimate ecological state corrected for sensor bias.",
        ],
    }
