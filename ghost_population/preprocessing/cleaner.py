"""Reproducible data cleaning, normalization, deduplication, and anomaly quarantining (Phase 14B)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ghost_population.datasets.schema import (
    UNIT_INTERVAL_HABITAT_COLS,
    UNIT_INTERVAL_SURVEY_COLS,
    WAVE_ORDER,
)
from ghost_population.datasets.validator import parse_score_raw


@dataclass
class CleanedGhostDataset:
    sites: pd.DataFrame
    species: pd.DataFrame
    habitat_by_wave: pd.DataFrame
    surveys: pd.DataFrame
    detector_outputs: pd.DataFrame
    reference_occupancy: pd.DataFrame
    report: dict[str, Any]


def _parse_reported_detection(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes"}:
        return 1.0
    if s in {"0", "0.0", "false", "no"}:
        return 0.0
    return float("nan")


def clean_ghost_tables(tables: dict[str, pd.DataFrame]) -> CleanedGhostDataset:
    """Canonicalize strings, fix percentage/%/boolean formats, quarantine OOB values, and deduplicate.

    Never deletes valid or outage observations blindly; preserves every original identifier
    and logs exact before/after counts for full auditability.
    """
    sites = tables["sites"].copy()
    species = tables["species"].copy()
    hab = tables["habitat_by_wave"].copy()
    surv = tables["surveys"].copy()
    det = tables["detector_outputs"].copy()
    ref = tables["reference_occupancy"].copy()

    # 1. Canonical string normalization
    sites["site_id"] = sites["site_id"].astype(str).str.strip().str.upper()
    sites["region"] = sites["region"].astype(str).str.strip().str.upper()

    species["species_id"] = species["species_id"].astype(str).str.strip().str.upper()
    species["guild"] = species["guild"].astype(str).str.strip().str.lower()

    ref["site_id"] = ref["site_id"].astype(str).str.strip().str.upper()
    ref["species_id"] = ref["species_id"].astype(str).str.strip().str.upper()
    ref["wave"] = ref["wave"].astype(str).str.strip().str.upper()
    ref["occupied"] = ref["occupied"].astype(int)

    hab["site_id"] = hab["site_id"].astype(str).str.strip().str.upper()
    hab["wave"] = hab["wave"].astype(str).str.strip().str.upper()

    surv["survey_id"] = surv["survey_id"].astype(str).str.strip().str.upper()
    surv["site_id"] = surv["site_id"].astype(str).str.strip().str.upper()
    surv["wave"] = surv["wave"].astype(str).str.strip().str.upper()
    surv["modality"] = surv["modality"].astype(str).str.strip().str.lower()
    surv["firmware"] = surv["firmware"].astype(str).str.strip().str.upper()
    surv["time_of_day"] = surv["time_of_day"].astype(str).str.strip().str.lower()

    det["survey_id"] = det["survey_id"].astype(str).str.strip().str.upper()
    det["species_id"] = det["species_id"].astype(str).str.strip().str.upper()

    # 2. Parse formatted detector strings
    det["reported_detection_clean"] = det["reported_detection"].map(_parse_reported_detection)
    det["model_score_parsed"] = det["model_score"].map(parse_score_raw)
    det["event_count_parsed"] = pd.to_numeric(det["event_count"], errors="coerce")

    # 3. Quarantine out-of-range sentinel noise -> NaN + explicit quality flags
    hab_oob_counts: dict[str, int] = {}
    hab["hab_oob_flags"] = 0
    for col in UNIT_INTERVAL_HABITAT_COLS:
        bad = (hab[col] < 0.0) | (hab[col] > 1.0)
        hab_oob_counts[col] = int(bad.sum())
        hab["hab_oob_flags"] += bad.astype(int)
        hab[col] = hab[col].where(~bad, np.nan)

    surv_oob_counts: dict[str, int] = {}
    surv["surv_oob_flags"] = 0
    bad_act = surv["active_minutes"].notna() & (
        (surv["active_minutes"] < 0.0) | (surv["active_minutes"] > surv["scheduled_minutes"])
    )
    surv_oob_counts["active_minutes"] = int(bad_act.sum())
    surv["surv_oob_flags"] += bad_act.astype(int)
    surv["active_minutes_clean"] = surv["active_minutes"].where(~bad_act, np.nan)

    for col in UNIT_INTERVAL_SURVEY_COLS:
        bad = surv[col].notna() & ((surv[col] < 0.0) | (surv[col] > 1.0))
        surv_oob_counts[col] = int(bad.sum())
        surv["surv_oob_flags"] += bad.astype(int)
        surv[col] = surv[col].where(~bad, np.nan)

    bad_score = det["model_score_parsed"].notna() & (
        (det["model_score_parsed"] < 0.0) | (det["model_score_parsed"] > 1.0)
    )
    bad_ec = det["event_count_parsed"].notna() & (det["event_count_parsed"] < 0.0)
    det_oob_counts = {
        "model_score": int(bad_score.sum()),
        "event_count": int(bad_ec.sum()),
    }
    det["det_oob_flags"] = bad_score.astype(int) + bad_ec.astype(int)
    det["model_score_clean"] = det["model_score_parsed"].where(~bad_score, np.nan)
    det["event_count_clean"] = det["event_count_parsed"].where(~bad_ec, np.nan)

    # 4. Deterministic deduplication prioritizing records with lower missingness
    hab["wave_idx"] = hab["wave"].map(WAVE_ORDER)
    hab["_null_score"] = hab[list(UNIT_INTERVAL_HABITAT_COLS)].isna().sum(axis=1)
    hab_before = len(hab)
    hab = (
        hab.sort_values(["site_id", "wave_idx", "_null_score"])
        .drop_duplicates(subset=["site_id", "wave"], keep="first")
        .drop(columns=["_null_score"])
        .reset_index(drop=True)
    )

    surv["wave_idx"] = surv["wave"].map(WAVE_ORDER)
    surv["_null_score"] = surv[["active_minutes_clean", *UNIT_INTERVAL_SURVEY_COLS]].isna().sum(axis=1)
    surv_before = len(surv)
    surv = (
        surv.sort_values(["site_id", "wave_idx", "replicate", "_null_score"])
        .drop_duplicates(subset=["survey_id"], keep="first")
        .drop(columns=["_null_score"])
        .reset_index(drop=True)
    )
    surv["effort_fraction"] = surv["active_minutes_clean"] / surv["scheduled_minutes"].astype(float)
    surv["is_outage"] = surv["active_minutes_clean"].eq(0.0)

    det["_null_score"] = (
        det[["reported_detection_clean", "model_score_clean", "event_count_clean"]].isna().sum(axis=1)
    )
    det_before = len(det)
    det = (
        det.sort_values(["survey_id", "species_id", "_null_score"])
        .drop_duplicates(subset=["survey_id", "species_id"], keep="first")
        .drop(columns=["_null_score"])
        .reset_index(drop=True)
    )

    # Keep only canonical columns in det output table
    det_out = det[
        [
            "survey_id",
            "species_id",
            "reported_detection_clean",
            "model_score_clean",
            "event_count_clean",
            "det_oob_flags",
        ]
    ].rename(
        columns={
            "reported_detection_clean": "reported_detection",
            "model_score_clean": "model_score",
            "event_count_clean": "event_count",
        }
    )

    # Drop temporary raw active_minutes and replace cleanly
    surv_out = surv.drop(columns=["active_minutes"]).rename(columns={"active_minutes_clean": "active_minutes"})

    # Impute missing habitat within the SAME site cleanly using temporal interpolation + site initial baseline
    # (never crosses site boundaries -> zero cross-site leakage!)
    hab_sorted = hab.sort_values(["site_id", "wave_idx"]).copy()
    for col in UNIT_INTERVAL_HABITAT_COLS:
        hab_sorted[f"{col}_was_missing"] = hab_sorted[col].isna().astype(int)
        hab_sorted[col] = (
            hab_sorted.groupby("site_id")[col]
            .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
        )
    # Fallback to initial_canopy for canopy if an entire site lacked canopy across all waves
    site_canopy_map = sites.set_index("site_id")["initial_canopy"].to_dict()
    mask_can = hab_sorted["canopy_fraction"].isna()
    if mask_can.any():
        hab_sorted.loc[mask_can, "canopy_fraction"] = hab_sorted.loc[mask_can, "site_id"].map(site_canopy_map)

    report = {
        "rows_before_dedup": {
            "habitat_by_wave": int(hab_before),
            "surveys": int(surv_before),
            "detector_outputs": int(det_before),
        },
        "rows_after_dedup": {
            "habitat_by_wave": int(len(hab_sorted)),
            "surveys": int(len(surv_out)),
            "detector_outputs": int(len(det_out)),
        },
        "duplicates_removed": {
            "habitat_by_wave": int(hab_before - len(hab_sorted)),
            "surveys": int(surv_before - len(surv_out)),
            "detector_outputs": int(det_before - len(det_out)),
        },
        "oob_quarantined_to_nan": {
            "habitat_by_wave": hab_oob_counts,
            "surveys": surv_oob_counts,
            "detector_outputs": det_oob_counts,
        },
        "structural_outage_surveys": int(surv_out["is_outage"].sum()),
        "orphan_detector_rows_after_normalization": int(
            (~det_out["survey_id"].isin(set(surv_out["survey_id"]))).sum()
        ),
    }

    return CleanedGhostDataset(
        sites=sites,
        species=species,
        habitat_by_wave=hab_sorted.reset_index(drop=True),
        surveys=surv_out,
        detector_outputs=det_out,
        reference_occupancy=ref,
        report=report,
    )
