"""Build evidence-based ecological profiles with strict isolation of held-out unfamiliar species."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SEASONS_INDIA: dict[str, list[int]] = {
    "Winter_Dec_Feb": [12, 1, 2],
    "Summer_PreMonsoon_Mar_May": [3, 4, 5],
    "SW_Monsoon_Jun_Sep": [6, 7, 8, 9],
    "PostMonsoon_Oct_Nov": [10, 11],
}

SENSITIVE_BIAS_LIMITATIONS = [
    "Occurrence counts reflect GBIF/citizen-science observation density, not true population abundance.",
    "Absence of occurrence records in a region or month does not prove biological absence.",
    "Elevation and habitat metadata are preserved only where recorded and are frequently unpopulated in GBIF citizen records.",
    "Nilgiris and Western Ghats counts use bounding-box approximations rather than official polygon boundaries.",
]


def _month_to_season(month: int) -> str:
    for season_name, months in SEASONS_INDIA.items():
        if month in months:
            return season_name
    return "UNKNOWN"


def _compute_species_profile(
    species_meta: dict[str, Any],
    sp_clean_df: pd.DataFrame,
    raw_count: int,
    quality_species_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute an ecological reference profile strictly from verified records."""
    import pandas as pd

    sp_code = str(species_meta["primary_label"])
    role = str(species_meta.get("role") or "UNKNOWN")
    valid_n = int(len(sp_clean_df))

    if valid_n == 0:
        return {
            "species_code": sp_code,
            "role": role,
            "common_name": species_meta.get("common_name"),
            "scientific_name": species_meta.get("scientific_name"),
            "total_raw_observations": int(raw_count),
            "valid_observation_count": 0,
            "western_ghats_observation_count": 0,
            "nilgiris_observation_count": 0,
            "distinct_locations_1km_grid": 0,
            "geographical_coverage": {"states_observed": 0, "state_wise_counts": {}},
            "monthly_distribution": {str(m): 0 for m in range(1, 13)},
            "seasonal_distribution": {s: 0 for s in SEASONS_INDIA},
            "elevation_distribution": {"available_count": 0, "completeness_pct": 0.0},
            "habitat_summary": {"available_count": 0, "completeness_pct": 0.0, "top_terms": {}},
            "data_completeness": {},
            "reference_reliability": "INSUFFICIENT",
            "quality_audit": quality_species_stats or {},
            "limitations": SENSITIVE_BIAS_LIMITATIONS,
        }

    # Aggregated state counts (preserving missing state label clearly)
    states_series = sp_clean_df["state"].fillna("UNSPECIFIED").astype(str).str.strip()
    states_series = states_series.replace({"": "UNSPECIFIED"})
    state_counts = {str(k): int(v) for k, v in states_series.value_counts().items()}

    # Spatial extent summary & aggregated 0.1-deg / 0.01-deg cells (no raw GPS dump)
    lats = pd.to_numeric(sp_clean_df["latitude"], errors="coerce").dropna()
    lons = pd.to_numeric(sp_clean_df["longitude"], errors="coerce").dropna()
    distinct_1km_cells = int(
        pd.DataFrame({"lat_c": lats.round(2), "lon_c": lons.round(2)}).drop_duplicates().shape[0]
    )
    grid_025_cells = [
        {"lat_bin": float(lat_b), "lon_bin": float(lon_b), "count": int(cnt)}
        for (lat_b, lon_b), cnt in (
            pd.DataFrame(
                {
                    "lat_b": (lats / 0.25).round() * 0.25,
                    "lon_b": (lons / 0.25).round() * 0.25,
                }
            )
            .value_counts()
            .items()
        )
    ]

    wg_count = int(sp_clean_df["is_within_western_ghats_bbox"].fillna(False).astype(bool).sum())
    nil_count = int(sp_clean_df["is_within_nilgiris_bbox"].fillna(False).astype(bool).sum())

    # Monthly & seasonal distributions (skip nulls without inventing months)
    months_num = pd.to_numeric(sp_clean_df["month"], errors="coerce").dropna().astype(int)
    months_num = months_num[(months_num >= 1) & (months_num <= 12)]
    monthly_dist = {str(m): int((months_num == m).sum()) for m in range(1, 13)}
    seasonal_dist = {s: 0 for s in SEASONS_INDIA}
    for m_val in months_num:
        s_name = _month_to_season(int(m_val))
        if s_name in seasonal_dist:
            seasonal_dist[s_name] += 1

    # Elevation summary (only where recorded)
    elev = pd.to_numeric(sp_clean_df["elevation"], errors="coerce").dropna()
    elev_n = int(len(elev))
    elev_summary: dict[str, Any] = {
        "available_count": elev_n,
        "completeness_pct": round(100.0 * elev_n / valid_n, 2),
    }
    if elev_n > 0:
        elev_summary.update(
            {
                "min_m": round(float(elev.min()), 1),
                "p10_m": round(float(np.percentile(elev, 10)), 1),
                "median_m": round(float(elev.median()), 1),
                "p90_m": round(float(np.percentile(elev, 90)), 1),
                "max_m": round(float(elev.max()), 1),
            }
        )

    # Habitat summary (only where recorded)
    hab = sp_clean_df["habitat"].dropna().astype(str).str.strip()
    hab = hab[hab != ""]
    hab_n = int(len(hab))
    hab_top = {str(k): int(v) for k, v in hab.str.lower().value_counts().head(10).items()}

    # Completeness metrics
    date_n = int(sp_clean_df["observation_date"].notna().sum())
    month_n = int(len(months_num))
    unc_n = int(sp_clean_df["coordinate_uncertainty"].notna().sum())
    data_completeness = {
        "coordinates_pct": round(100.0 * len(lats) / valid_n, 2),
        "observation_date_pct": round(100.0 * date_n / valid_n, 2),
        "month_pct": round(100.0 * month_n / valid_n, 2),
        "elevation_pct": round(100.0 * elev_n / valid_n, 2),
        "habitat_pct": round(100.0 * hab_n / valid_n, 2),
        "coordinate_uncertainty_pct": round(100.0 * unc_n / valid_n, 2),
    }

    if valid_n >= 500 and distinct_1km_cells >= 100 and month_n >= 400:
        reliability = "HIGH"
    elif valid_n >= 100 and distinct_1km_cells >= 25:
        reliability = "MODERATE"
    else:
        reliability = "LOW"

    return {
        "species_code": sp_code,
        "role": role,
        "common_name": species_meta.get("common_name"),
        "scientific_name": species_meta.get("scientific_name"),
        "total_raw_observations": int(raw_count),
        "valid_observation_count": valid_n,
        "western_ghats_observation_count": wg_count,
        "nilgiris_observation_count": nil_count,
        "distinct_locations_1km_grid": distinct_1km_cells,
        "geographical_coverage": {
            "states_observed": len([k for k in state_counts if k != "UNSPECIFIED"]),
            "state_wise_counts": state_counts,
            "lat_min": round(float(lats.min()), 2) if len(lats) else None,
            "lat_max": round(float(lats.max()), 2) if len(lats) else None,
            "lon_min": round(float(lons.min()), 2) if len(lons) else None,
            "lon_max": round(float(lons.max()), 2) if len(lons) else None,
            "spatial_grid_025deg": grid_025_cells,
        },
        "monthly_distribution": monthly_dist,
        "seasonal_distribution": seasonal_dist,
        "elevation_distribution": elev_summary,
        "habitat_summary": {
            "available_count": hab_n,
            "completeness_pct": round(100.0 * hab_n / valid_n, 2),
            "top_terms": hab_top,
        },
        "data_completeness": data_completeness,
        "reference_reliability": reliability,
        "quality_audit": quality_species_stats or {},
        "limitations": SENSITIVE_BIAS_LIMITATIONS,
    }


def generate_species_profiles(
    species_list: list[dict[str, Any]],
    cleaned_df: pd.DataFrame,
    quality_report: dict[str, Any] | None = None,
    metadata_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate ecological profiles and persist known vs held-out unfamiliar profiles separately."""
    import pandas as pd

    per_sp_quality = (quality_report or {}).get("per_species", {})

    known_profiles: dict[str, Any] = {}
    unfamiliar_profiles: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for sp in species_list:
        sp_code = str(sp["primary_label"])
        role = str(sp.get("role") or "UNKNOWN")
        sp_df = (
            cleaned_df[cleaned_df["species_code"] == sp_code]
            if not cleaned_df.empty and "species_code" in cleaned_df.columns
            else pd.DataFrame()
        )
        sp_q = per_sp_quality.get(sp_code, {})
        raw_count = int(sp_q.get("raw_records", len(sp_df)))
        profile = _compute_species_profile(sp, sp_df, raw_count=raw_count, quality_species_stats=sp_q)

        if role == "KNOWN":
            known_profiles[sp_code] = profile
        else:
            unfamiliar_profiles[sp_code] = profile

        elev = profile["elevation_distribution"]
        hab = profile["habitat_summary"]
        comp = profile["data_completeness"]
        csv_rows.append(
            {
                "species_code": sp_code,
                "role": role,
                "common_name": sp.get("common_name"),
                "scientific_name": sp.get("scientific_name"),
                "total_raw_observations": profile["total_raw_observations"],
                "valid_observation_count": profile["valid_observation_count"],
                "western_ghats_observation_count": profile["western_ghats_observation_count"],
                "nilgiris_observation_count": profile["nilgiris_observation_count"],
                "states_observed": profile["geographical_coverage"]["states_observed"],
                "distinct_locations_1km_grid": profile["distinct_locations_1km_grid"],
                "elevation_available_count": elev.get("available_count", 0),
                "elevation_median_m": elev.get("median_m"),
                "habitat_available_count": hab.get("available_count", 0),
                "month_completeness_pct": comp.get("month_pct", 0.0),
                "elevation_completeness_pct": comp.get("elevation_pct", 0.0),
                "habitat_completeness_pct": comp.get("habitat_pct", 0.0),
                "reference_reliability": profile["reference_reliability"],
            }
        )

    payload_known = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "KNOWN_SPECIES_ONLY",
        "leakage_protection": (
            "Held-out unfamiliar species (ashpri1, grejun2, mawthr1, whcbar1) are excluded "
            "from this file and stored separately for post-evaluation scientific analysis only."
        ),
        "species_profiles": known_profiles,
    }
    payload_unfamiliar = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "HOLDOUT_UNFAMILIAR_POSTHOC_ONLY",
        "leakage_warning": (
            "DO NOT expose to closed-set classifiers, threshold calibration, or "
            "unfamiliar-species detection during training or primary evaluation."
        ),
        "species_profiles": unfamiliar_profiles,
    }
    payload_combined_index = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "known_species_count": len(known_profiles),
        "unfamiliar_species_count": len(unfamiliar_profiles),
        "isolation_policy": (
            "Operational ecological lookup uses known_species profiles only. "
            "Unfamiliar profiles are isolated in unfamiliar_ecological_profiles.json."
        ),
        "known_profiles": known_profiles,
        "unfamiliar_profiles_path": "datasets/metadata/unfamiliar_ecological_profiles.json",
    }

    if metadata_dir is not None:
        metadata_dir = Path(metadata_dir)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(csv_rows).to_csv(metadata_dir / "species_ecological_profiles.csv", index=False)
        with (metadata_dir / "known_ecological_profiles.json").open("w", encoding="utf-8") as fh:
            json.dump(payload_known, fh, indent=2, ensure_ascii=False)
        with (metadata_dir / "unfamiliar_ecological_profiles.json").open("w", encoding="utf-8") as fh:
            json.dump(payload_unfamiliar, fh, indent=2, ensure_ascii=False)
        with (metadata_dir / "species_ecological_profiles.json").open("w", encoding="utf-8") as fh:
            json.dump(payload_combined_index, fh, indent=2, ensure_ascii=False)

    return {
        "known_profiles": known_profiles,
        "unfamiliar_profiles": unfamiliar_profiles,
        "summary_df": pd.DataFrame(csv_rows),
    }
