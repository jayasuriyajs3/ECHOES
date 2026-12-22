"""Configuration loading and validation utilities for ECHOES."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_CONFIG_FILES: tuple[str, ...] = (
    "configs/config.yaml",
    "configs/species.yaml",
    "configs/datasets.yaml",
    "configs/training.yaml",
)

EXPECTED_OBSERVATION_CATEGORIES: tuple[str, ...] = (
    "KNOWN",
    "POTENTIALLY_UNFAMILIAR",
    "NOISE",
    "AMBIGUOUS",
)


def get_project_root(start_path: Path | None = None) -> Path:
    """Resolve the ECHOES project root directory."""
    if start_path is not None:
        return start_path.resolve()
    return Path(__file__).resolve().parents[3]


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file and ensure the root object is a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of YAML file: {path}")
    return data


def validate_project_configs(project_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load and validate all required Phase 1 YAML configuration files."""
    root = get_project_root(project_root)
    loaded: dict[str, dict[str, Any]] = {}

    for rel_path in REQUIRED_CONFIG_FILES:
        loaded[rel_path] = load_yaml_file(root / rel_path)

    main_cfg = loaded["configs/config.yaml"]
    if main_cfg.get("project", {}).get("random_seed") != 42:
        raise ValueError("configs/config.yaml project.random_seed must be 42")

    taxonomy_cfg = main_cfg.get("taxonomy_and_decisions", {})
    categories = tuple(taxonomy_cfg.get("allowed_observation_categories", []))
    if categories != EXPECTED_OBSERVATION_CATEGORIES:
        raise ValueError(
            "configs/config.yaml taxonomy_and_decisions.allowed_observation_categories "
            f"must match {EXPECTED_OBSERVATION_CATEGORIES}"
        )
    if taxonomy_cfg.get("allow_automatic_new_species_claim") is not False:
        raise ValueError(
            "configs/config.yaml must disable allow_automatic_new_species_claim"
        )

    species_cfg = loaded["configs/species.yaml"]
    species_list = species_cfg.get("species")
    if not isinstance(species_list, list):
        raise ValueError("configs/species.yaml species must be a list")

    known_ids = species_cfg.get("known_species_ids", [])
    unfamiliar_ids = species_cfg.get("holdout_unfamiliar_species_ids", [])
    if set(known_ids) & set(unfamiliar_ids):
        raise ValueError("known_species_ids and holdout_unfamiliar_species_ids must be disjoint")

    for entry in species_list:
        if not isinstance(entry, dict) or not entry.get("primary_label") or not entry.get("scientific_name"):
            raise ValueError("Each verified entry in configs/species.yaml must define primary_label and scientific_name")

    datasets_cfg = loaded["configs/datasets.yaml"]
    if datasets_cfg.get("splits", {}).get("random_seed") != 42:
        raise ValueError("configs/datasets.yaml splits.random_seed must be 42")

    training_cfg = loaded["configs/training.yaml"]
    if training_cfg.get("reproducibility", {}).get("random_seed") != 42:
        raise ValueError("configs/training.yaml reproducibility.random_seed must be 42")

    return loaded
