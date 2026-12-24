"""Preliminary ecological plausibility lookup module with unfamiliar-species leakage guard."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from echoes.ecology.species_profiles import SENSITIVE_BIAS_LIMITATIONS
from echoes.ingestion.birdclef import NILGIRIS_BOUNDS, WESTERN_GHATS_BOUNDS

HOLDOUT_UNFAMILIAR_SPECIES = frozenset({"ashpri1", "grejun2", "mawthr1", "whcbar1"})


@dataclass(frozen=True)
class PlausibilityCriteria:
    """Configurable, transparent criteria for preliminary ecological reference lookup."""

    min_reference_samples: int = 30
    spatial_radius_deg: float = 0.75
    min_spatial_support_records: int = 3
    min_background_coverage_records: int = 30
    min_monthly_share_supported: float = 0.015
    min_quarterly_share_supported: float = 0.05
    elevation_margin_m: float = 350.0


@dataclass
class EcologicalAssessment:
    """Structured ecological plausibility response (not a calibrated probability)."""

    species_code: str
    interpretation: str  # SUPPORTED | UNUSUAL | INSUFFICIENT_EVIDENCE
    geographic_support: str
    seasonal_support: str
    elevation_compatibility: str
    habitat_support: str
    reference_sample_size: int
    data_completeness: dict[str, float]
    supporting_evidence: list[str]
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _grid_distance_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return math.hypot(lat1 - lat2, lon1 - lon2)


class EcologicalPlausibilityLookup:
    """Reference lookup against cleaned GBIF species ecological profiles.

    Enforces isolation of held-out unfamiliar species by default so open-set
    evaluation never leaks unfamiliar identity labels or ecological profiles.
    """

    def __init__(
        self,
        known_profiles: dict[str, dict[str, Any]],
        unfamiliar_profiles: dict[str, dict[str, Any]] | None = None,
        allow_unfamiliar_posthoc: bool = False,
        criteria: PlausibilityCriteria | None = None,
    ) -> None:
        self.criteria = criteria or PlausibilityCriteria()
        self.allow_unfamiliar_posthoc = allow_unfamiliar_posthoc
        self._profiles: dict[str, dict[str, Any]] = {
            k: v for k, v in known_profiles.items() if k not in HOLDOUT_UNFAMILIAR_SPECIES
        }
        if allow_unfamiliar_posthoc and unfamiliar_profiles:
            for k, v in unfamiliar_profiles.items():
                self._profiles[k] = v

        # Precompute aggregate known-profile spatial & monthly survey density
        # to distinguish missing reference coverage from genuine ecological anomaly.
        self._all_spatial_cells: list[tuple[float, float, int]] = []
        self._all_monthly_totals: dict[int, int] = {m: 0 for m in range(1, 13)}
        lats_min: list[float] = []
        lats_max: list[float] = []
        lons_min: list[float] = []
        lons_max: list[float] = []
        for sp_code, prof in self._profiles.items():
            if sp_code in HOLDOUT_UNFAMILIAR_SPECIES:
                continue
            gc = prof.get("geographical_coverage") or {}
            for cell in gc.get("spatial_grid_025deg") or []:
                self._all_spatial_cells.append(
                    (float(cell["lat_bin"]), float(cell["lon_bin"]), int(cell["count"]))
                )
            if gc.get("lat_min") is not None and gc.get("lat_max") is not None:
                lats_min.append(float(gc["lat_min"]))
                lats_max.append(float(gc["lat_max"]))
            if gc.get("lon_min") is not None and gc.get("lon_max") is not None:
                lons_min.append(float(gc["lon_min"]))
                lons_max.append(float(gc["lon_max"]))
            for m_str, cnt in (prof.get("monthly_distribution") or {}).items():
                m_int = int(m_str)
                if 1 <= m_int <= 12:
                    self._all_monthly_totals[m_int] += int(cnt)

        self._ref_bbox: dict[str, float] | None = (
            {
                "lat_min": min(lats_min),
                "lat_max": max(lats_max),
                "lon_min": min(lons_min),
                "lon_max": max(lons_max),
            }
            if lats_min and lons_min
            else None
        )

    @classmethod
    def from_metadata_dir(
        cls,
        metadata_dir: Path,
        allow_unfamiliar_posthoc: bool = False,
        criteria: PlausibilityCriteria | None = None,
    ) -> "EcologicalPlausibilityLookup":
        known_path = Path(metadata_dir) / "known_ecological_profiles.json"
        if not known_path.exists():
            raise FileNotFoundError(f"Missing known ecological profiles file: {known_path}")
        with known_path.open("r", encoding="utf-8") as fh:
            known_data = json.load(fh).get("species_profiles", {})

        unfamiliar_data = None
        if allow_unfamiliar_posthoc:
            unfam_path = Path(metadata_dir) / "unfamiliar_ecological_profiles.json"
            if unfam_path.exists():
                with unfam_path.open("r", encoding="utf-8") as fh:
                    unfamiliar_data = json.load(fh).get("species_profiles", {})

        return cls(
            known_profiles=known_data,
            unfamiliar_profiles=unfamiliar_data,
            allow_unfamiliar_posthoc=allow_unfamiliar_posthoc,
            criteria=criteria,
        )

    def assess(
        self,
        species_code: str,
        latitude: float | None,
        longitude: float | None,
        month: int | None,
        elevation: float | None = None,
        habitat: str | None = None,
    ) -> EcologicalAssessment:
        """Assess preliminary ecological plausibility without claiming calibrated probabilities."""
        if species_code in HOLDOUT_UNFAMILIAR_SPECIES and not self.allow_unfamiliar_posthoc:
            return EcologicalAssessment(
                species_code=species_code,
                interpretation="INSUFFICIENT_EVIDENCE",
                geographic_support="WITHHELD_HELD_OUT_SPECIES",
                seasonal_support="WITHHELD_HELD_OUT_SPECIES",
                elevation_compatibility="WITHHELD_HELD_OUT_SPECIES",
                habitat_support="WITHHELD_HELD_OUT_SPECIES",
                reference_sample_size=0,
                data_completeness={},
                supporting_evidence=[],
                limitations=[
                    "Held-out unfamiliar species ecological profiles are isolated during training and primary evaluation."
                ],
            )

        profile = self._profiles.get(species_code)
        if not profile or int(profile.get("valid_observation_count", 0)) < self.criteria.min_reference_samples:
            sample_n = int(profile.get("valid_observation_count", 0)) if profile else 0
            return EcologicalAssessment(
                species_code=species_code,
                interpretation="INSUFFICIENT_EVIDENCE",
                geographic_support="INSUFFICIENT_REFERENCE_DATA",
                seasonal_support="INSUFFICIENT_REFERENCE_DATA",
                elevation_compatibility="UNAVAILABLE",
                habitat_support="UNAVAILABLE",
                reference_sample_size=sample_n,
                data_completeness=(profile or {}).get("data_completeness", {}),
                supporting_evidence=[],
                limitations=[
                    f"Reference sample size ({sample_n}) is below minimum threshold ({self.criteria.min_reference_samples}) or species unavailable."
                ]
                + SENSITIVE_BIAS_LIMITATIONS,
            )

        sample_n = int(profile["valid_observation_count"])
        completeness = dict(profile.get("data_completeness") or {})
        evidence: list[str] = []
        limitations = list(SENSITIVE_BIAS_LIMITATIONS)
        unusual_signals = 0
        insufficient_signals = 0

        # 1. Geographic support using aggregated 0.25-deg bins
        if latitude is None or longitude is None:
            geo_support = "INSUFFICIENT_INPUT_COORDINATES"
            insufficient_signals += 1
            limitations.append("Observation coordinates were not supplied.")
        else:
            gc = profile.get("geographical_coverage") or {}
            bins = gc.get("spatial_grid_025deg") or []
            nearby_count = sum(
                int(cell["count"])
                for cell in bins
                if _grid_distance_deg(latitude, longitude, float(cell["lat_bin"]), float(cell["lon_bin"]))
                <= self.criteria.spatial_radius_deg
            )
            bg_nearby = sum(
                cnt
                for b_lat, b_lon, cnt in self._all_spatial_cells
                if _grid_distance_deg(latitude, longitude, b_lat, b_lon)
                <= self.criteria.spatial_radius_deg
            )
            ref_box = self._ref_bbox
            in_ref_bbox = (
                ref_box is not None
                and (ref_box["lat_min"] - self.criteria.spatial_radius_deg)
                <= latitude
                <= (ref_box["lat_max"] + self.criteria.spatial_radius_deg)
                and (ref_box["lon_min"] - self.criteria.spatial_radius_deg)
                <= longitude
                <= (ref_box["lon_max"] + self.criteria.spatial_radius_deg)
            )
            in_nilgiris = (
                NILGIRIS_BOUNDS["lat_min"] <= latitude <= NILGIRIS_BOUNDS["lat_max"]
                and NILGIRIS_BOUNDS["lon_min"] <= longitude <= NILGIRIS_BOUNDS["lon_max"]
            )
            in_wg = (
                WESTERN_GHATS_BOUNDS["lat_min"] <= latitude <= WESTERN_GHATS_BOUNDS["lat_max"]
                and WESTERN_GHATS_BOUNDS["lon_min"] <= longitude <= WESTERN_GHATS_BOUNDS["lon_max"]
            )
            if nearby_count >= self.criteria.min_spatial_support_records:
                geo_support = "SUPPORTED"
                evidence.append(
                    f"{nearby_count} cleaned GBIF reference records occur within ~{self.criteria.spatial_radius_deg} deg "
                    f"(Nilgiris_bbox={in_nilgiris}, WesternGhats_bbox={in_wg})."
                )
            elif not in_ref_bbox or bg_nearby < self.criteria.min_background_coverage_records:
                geo_support = "INSUFFICIENT_EVIDENCE"
                insufficient_signals += 1
                evidence.append(
                    f"Regional GBIF reference extract lacks sufficient survey coverage near observation "
                    f"(candidate_nearby={nearby_count}, background_reference_nearby={bg_nearby}, "
                    f"within_reference_bbox={in_ref_bbox}); absence of nearby records does not indicate an anomaly."
                )
                limitations.append(
                    "Coordinates lie outside dense GBIF Indian survey coverage; missing local reference records mean INSUFFICIENT_EVIDENCE rather than ecological rarity."
                )
            else:
                geo_support = "UNUSUAL"
                unusual_signals += 1
                evidence.append(
                    f"Sufficient local GBIF survey coverage exists ({bg_nearby} records across known reference species "
                    f"within ~{self.criteria.spatial_radius_deg} deg), yet candidate has only {nearby_count} nearby record(s)."
                )

        # 2. Seasonal support (accounting for Phase 3C quarterly GBIF sampling quota skew)
        monthly_dist = profile.get("monthly_distribution") or {}
        total_dated = sum(int(v) for v in monthly_dist.values())
        if month is None or not (1 <= int(month) <= 12) or total_dated < self.criteria.min_reference_samples:
            seasonal_support = "INSUFFICIENT_EVIDENCE"
            insufficient_signals += 1
            limitations.append("Month unavailable or insufficient dated reference records.")
        else:
            m_int = int(month)
            m_count = int(monthly_dist.get(str(m_int), 0))
            m_share = m_count / total_dated
            q_idx = (m_int - 1) // 3
            q_months = [1 + 3 * q_idx, 2 + 3 * q_idx, 3 + 3 * q_idx]
            q_count = sum(int(monthly_dist.get(str(qm), 0)) for qm in q_months)
            q_share = q_count / total_dated
            global_m_total = self._all_monthly_totals.get(m_int, 0)
            active_months = [v for v in self._all_monthly_totals.values() if v > 0]
            mean_m_total = (sum(active_months) / len(active_months)) if active_months else 0.0

            if m_share >= self.criteria.min_monthly_share_supported and m_count >= 2:
                seasonal_support = "SUPPORTED"
                evidence.append(
                    f"Month {m_int} accounts for {m_count}/{total_dated} ({100.0 * m_share:.1f}%) dated reference records."
                )
            elif (
                m_count >= 1
                and q_count >= 5
                and q_share >= self.criteria.min_quarterly_share_supported
                and mean_m_total > 0.0
                and global_m_total < 0.35 * mean_m_total
            ):
                seasonal_support = "SUPPORTED"
                evidence.append(
                    f"Month {m_int} has verified presence ({m_count} record(s)) and strong quarterly coverage "
                    f"(Q{q_idx + 1}: {q_count}/{total_dated}, {100.0 * q_share:.1f}%); low single-month share "
                    f"reflects Phase 3C quarterly GBIF sampling concentration rather than true seasonal absence."
                )
                limitations.append(
                    "GBIF seasonal extract is heavily concentrated in Jan/Apr/Jul/Oct due to reproducible quarterly quota sampling."
                )
            elif m_count == 0 and mean_m_total > 0.0 and global_m_total < 0.25 * mean_m_total:
                seasonal_support = "INSUFFICIENT_EVIDENCE"
                insufficient_signals += 1
                limitations.append(
                    f"Month {m_int} is severely under-sampled across the GBIF reference extract ({global_m_total} total records across species)."
                )
            else:
                seasonal_support = "UNUSUAL"
                unusual_signals += 1
                evidence.append(
                    f"Month {m_int} is rarely or unrecorded ({m_count}/{total_dated}, {100.0 * m_share:.2f}%; "
                    f"Q{q_idx + 1}={q_count}/{total_dated}) despite adequate seasonal survey sampling."
                )

        # 3. Elevation compatibility where available
        elev_dist = profile.get("elevation_distribution") or {}
        elev_n = int(elev_dist.get("available_count") or 0)
        if elevation is None:
            elev_compat = "NOT_PROVIDED"
        elif elev_n < 15 or "p10_m" not in elev_dist or "p90_m" not in elev_dist:
            elev_compat = "INSUFFICIENT_EVIDENCE"
            limitations.append(
                f"Reference elevation metadata sparse (only {elev_n} records include elevation)."
            )
        else:
            low_m = max(0.0, float(elev_dist["min_m"]) - self.criteria.elevation_margin_m)
            high_m = float(elev_dist["max_m"]) + self.criteria.elevation_margin_m
            if low_m <= float(elevation) <= high_m:
                elev_compat = "SUPPORTED"
                evidence.append(
                    f"Elevation {elevation:.0f}m aligns with observed GBIF range [{elev_dist['min_m']}m, {elev_dist['max_m']}m] (n={elev_n})."
                )
            else:
                elev_compat = "UNUSUAL"
                unusual_signals += 1
                evidence.append(
                    f"Elevation {elevation:.0f}m lies outside observed GBIF range [{elev_dist['min_m']}m, {elev_dist['max_m']}m] +/- {self.criteria.elevation_margin_m:.0f}m."
                )

        # 4. Habitat support where available
        hab_summary = profile.get("habitat_summary") or {}
        hab_n = int(hab_summary.get("available_count") or 0)
        top_terms = set((hab_summary.get("top_terms") or {}).keys())
        if not habitat or not str(habitat).strip():
            habitat_support = "NOT_PROVIDED"
        elif hab_n < 15 or not top_terms:
            habitat_support = "INSUFFICIENT_EVIDENCE"
            limitations.append(
                f"Reference habitat metadata unavailable or sparse (only {hab_n} records include habitat)."
            )
        else:
            hab_lower = str(habitat).strip().lower()
            matched_terms = [term for term in top_terms if term in hab_lower or hab_lower in term]
            if matched_terms:
                habitat_support = "SUPPORTED"
                evidence.append(f"Habitat '{habitat}' matches recorded GBIF habitat terms {matched_terms}.")
            else:
                habitat_support = "UNUSUAL"
                evidence.append(
                    f"Habitat '{habitat}' did not match sparse top recorded GBIF terms (n={hab_n}); do not reject on this basis alone."
                )

        # Overall interpretation (never reject solely due to missing metadata;
        # require regional spatial support or verified local anomaly before claiming UNUSUAL/SUPPORTED)
        if unusual_signals > 0:
            interpretation = "UNUSUAL"
        elif geo_support == "SUPPORTED":
            interpretation = "SUPPORTED"
        else:
            interpretation = "INSUFFICIENT_EVIDENCE"

        return EcologicalAssessment(
            species_code=species_code,
            interpretation=interpretation,
            geographic_support=geo_support,
            seasonal_support=seasonal_support,
            elevation_compatibility=elev_compat,
            habitat_support=habitat_support,
            reference_sample_size=sample_n,
            data_completeness=completeness,
            supporting_evidence=evidence,
            limitations=limitations,
        )
