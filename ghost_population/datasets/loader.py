"""Reproducible data loading helpers for The Ghost Population challenge (read-only over raw CSVs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "ghost_population.yaml"


def load_ghost_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration for Ghost Population."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_project_root(config_path: Path | None = None) -> Path:
    return (config_path or DEFAULT_CONFIG_PATH).resolve().parents[1]


def load_raw_tables(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all 6 official CSV tables without mutating source files on disk.

    Note: ``detector_outputs.csv`` is read with ``dtype=str`` on string/mixed fields
    so percentage-formatted scores and boolean strings (``true``/``false``) are preserved
    explicitly for audit and deterministic parsing.
    """
    return {
        "sites": pd.read_csv(raw_dir / "sites.csv"),
        "species": pd.read_csv(raw_dir / "species.csv"),
        "habitat_by_wave": pd.read_csv(raw_dir / "habitat_by_wave.csv"),
        "surveys": pd.read_csv(raw_dir / "surveys.csv"),
        "detector_outputs": pd.read_csv(raw_dir / "detector_outputs.csv", dtype=str),
        "reference_occupancy": pd.read_csv(raw_dir / "reference_occupancy.csv"),
    }


def partition_sites(sites_df: pd.DataFrame, ref_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return sorted (cal_sites, blind_sites) strictly from reference_occupancy coverage."""
    cal = sorted(ref_df["site_id"].astype(str).str.strip().str.upper().unique().tolist())
    all_sites = sorted(sites_df["site_id"].astype(str).str.strip().str.upper().unique().tolist())
    cal_set = set(cal)
    blind = [s for s in all_sites if s not in cal_set]
    return cal, blind
