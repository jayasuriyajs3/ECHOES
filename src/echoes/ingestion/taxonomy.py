"""Taxonomic name normalization and eBird taxonomy lookup utilities."""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize_species_name(name: str | None) -> str:
    """Normalize a scientific or common species name for reliable matching.

    Strips accents/diacritics, collapses whitespace, removes parenthetical
    annotations, and lowercases the result.
    """
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return ""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def normalize_scientific_binomial(scientific_name: str | None) -> str:
    """Extract normalized binomial (Genus species) from a scientific name."""
    norm = normalize_species_name(scientific_name)
    parts = norm.split()
    if len(parts) >= 2:
        return f"{parts[0]} {parts[1]}"
    return norm


def load_ebird_taxonomy(taxonomy_csv: Path) -> pd.DataFrame:
    """Load eBird taxonomy CSV and add normalized lookup keys."""
    import pandas as pd

    df = pd.read_csv(taxonomy_csv, low_memory=False)
    df["norm_sci_name"] = df["SCI_NAME"].map(normalize_species_name)
    df["norm_binomial"] = df["SCI_NAME"].map(normalize_scientific_binomial)
    df["norm_com_name"] = df["PRIMARY_COM_NAME"].map(normalize_species_name)
    return df


def build_taxonomy_lookup(taxonomy_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Build a mapping from SPECIES_CODE to taxonomy record dictionary."""
    lookup: dict[str, dict[str, Any]] = {}
    for row in taxonomy_df.to_dict(orient="records"):
        code = str(row.get("SPECIES_CODE", "")).strip()
        if code:
            lookup[code] = row
    return lookup
