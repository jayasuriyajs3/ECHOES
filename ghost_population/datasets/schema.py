"""Canonical schemas, constants, and validation specs for The Ghost Population dataset."""

from __future__ import annotations

from dataclasses import dataclass


VALID_REGIONS: tuple[str, ...] = ("CENTRAL", "NORTH", "SOUTH")
VALID_WAVES: tuple[str, ...] = ("W0", "W1", "W2", "W3")
WAVE_ORDER: dict[str, int] = {w: i for i, w in enumerate(VALID_WAVES)}
VALID_MODALITIES: tuple[str, ...] = ("audio", "camera")
VALID_FIRMWARE: tuple[str, ...] = ("F1", "F2")
VALID_TIME_OF_DAY: tuple[str, ...] = ("dawn", "day", "night")

UNIT_INTERVAL_HABITAT_COLS: tuple[str, ...] = (
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
)
UNIT_INTERVAL_SURVEY_COLS: tuple[str, ...] = (
    "noise_index",
    "obstruction_index",
    "rain_index",
)


@dataclass(frozen=True)
class TableSchema:
    name: str
    filename: str
    primary_key: tuple[str, ...]
    required_columns: tuple[str, ...]
    description: str


TABLE_SCHEMAS: dict[str, TableSchema] = {
    "sites": TableSchema(
        name="sites",
        filename="sites.csv",
        primary_key=("site_id",),
        required_columns=(
            "site_id",
            "region",
            "elevation_m",
            "initial_canopy",
            "initial_isolation",
            "audit_cost",
        ),
        description="Static geographic, topographic, baseline habitat, and field-audit cost metadata for all 120 monitoring sites.",
    ),
    "species": TableSchema(
        name="species",
        filename="species.csv",
        primary_key=("species_id",),
        required_columns=(
            "species_id",
            "guild",
            "audio_suitability",
            "camera_suitability",
            "conservation_weight",
        ),
        description="Ecological guild, modality suitability parameters, and conservation priority weights for the 10 target taxa.",
    ),
    "habitat_by_wave": TableSchema(
        name="habitat_by_wave",
        filename="habitat_by_wave.csv",
        primary_key=("site_id", "wave"),
        required_columns=(
            "site_id",
            "wave",
            "canopy_fraction",
            "fragmentation",
            "disturbance_index",
            "water_availability",
        ),
        description="Dynamic site habitat metrics across waves W0–W3.",
    ),
    "surveys": TableSchema(
        name="surveys",
        filename="surveys.csv",
        primary_key=("survey_id",),
        required_columns=(
            "survey_id",
            "site_id",
            "wave",
            "replicate",
            "modality",
            "scheduled_minutes",
            "active_minutes",
            "noise_index",
            "obstruction_index",
            "rain_index",
            "firmware",
            "time_of_day",
        ),
        description="Replicate-level autonomous audio/camera deployment logs including sampling effort, weather/noise covariates, and detector firmware.",
    ),
    "detector_outputs": TableSchema(
        name="detector_outputs",
        filename="detector_outputs.csv",
        primary_key=("survey_id", "species_id"),
        required_columns=(
            "survey_id",
            "species_id",
            "reported_detection",
            "model_score",
            "event_count",
        ),
        description="Synthetic classifier outputs (binary reported_detection, continuous model_score, event_count) per survey x species.",
    ),
    "reference_occupancy": TableSchema(
        name="reference_occupancy",
        filename="reference_occupancy.csv",
        primary_key=("site_id", "species_id", "wave"),
        required_columns=("site_id", "species_id", "wave", "occupied"),
        description="Ground-truth species presence labels for the 60 labelled CAL sites across waves W0–W3 (2,400 rows). Strictly withheld for BLIND sites.",
    ),
}
