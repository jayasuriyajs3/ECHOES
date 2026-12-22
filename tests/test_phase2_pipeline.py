"""Phase 2 automated tests for metadata parsing, normalization, selection, and API handling."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.birdclef import analyse_birdclef_metadata, parse_secondary_labels  # noqa: E402
from echoes.ingestion.inaturalist import INaturalistClient  # noqa: E402
from echoes.ingestion.species_selection import (  # noqa: E402
    SelectionPreferences,
    build_species_availability_matrix,
    select_known_and_unfamiliar_species,
)
from echoes.ingestion.taxonomy import (  # noqa: E402
    normalize_scientific_binomial,
    normalize_species_name,
)
from echoes.utils.config import validate_project_configs  # noqa: E402


def test_species_name_normalization() -> None:
    assert normalize_species_name("Pycnonotus jocosus (Linnaeus, 1758)") == "pycnonotus jocosus"
    assert normalize_species_name("  Myophonus   horsfieldii ") == "myophonus horsfieldii"
    assert normalize_species_name("Larvivora brünnea") == "larvivora brunnea"
    assert normalize_species_name(None) == ""
    assert normalize_scientific_binomial("Psilopogon viridis (Boddaert)") == "psilopogon viridis"


def test_secondary_label_parsing_and_missing_values(tmp_path: Path) -> None:
    assert parse_secondary_labels("[]") == []
    assert parse_secondary_labels(None) == []
    assert parse_secondary_labels("['rewbul', 'copbar1']") == ["rewbul", "copbar1"]

    sample_csv = tmp_path / "train_metadata.csv"
    df = pd.DataFrame(
        [
            {
                "primary_label": "rewbul",
                "secondary_labels": "['copbar1']",
                "type": "['song']",
                "latitude": 11.4,
                "longitude": 76.7,
                "scientific_name": "Pycnonotus jocosus",
                "common_name": "Red-whiskered Bulbul",
                "author": "Recordist A",
                "license": "CC BY-NC-SA 4.0",
                "rating": 4.5,
                "url": "https://xeno-canto.org/1",
                "filename": "rewbul/XC1.ogg",
            },
            {
                "primary_label": "rewbul",
                "secondary_labels": "[]",
                "type": "['call']",
                "latitude": None,
                "longitude": None,
                "scientific_name": "Pycnonotus jocosus",
                "common_name": "Red-whiskered Bulbul",
                "author": "Recordist B",
                "license": "CC BY-NC-SA 4.0",
                "rating": None,
                "url": "https://xeno-canto.org/2",
                "filename": "rewbul/XC2.ogg",
            },
        ]
    )
    df.to_csv(sample_csv, index=False)

    species_df, summary = analyse_birdclef_metadata(sample_csv)
    assert summary["total_recordings"] == 2
    assert summary["missing_values"]["latitude"] == 1
    assert summary["missing_values"]["rating"] == 1
    assert summary["secondary_labels_not_in_primary"] == ["copbar1"]
    assert int(species_df.loc[0, "primary_recordings"]) == 2
    assert int(species_df.loc[0, "missing_rating_recordings"]) == 1


def test_duplicate_identification(tmp_path: Path) -> None:
    sample_csv = tmp_path / "dup_metadata.csv"
    row = {
        "primary_label": "asikoe2",
        "secondary_labels": "[]",
        "type": "['call']",
        "latitude": 10.3,
        "longitude": 77.2,
        "scientific_name": "Eudynamys scolopaceus",
        "common_name": "Asian Koel",
        "author": "Recordist X",
        "license": "CC BY-NC-SA 4.0",
        "rating": 4.0,
        "url": "https://xeno-canto.org/99",
        "filename": "asikoe2/XC99.ogg",
    }
    pd.DataFrame([row, row]).to_csv(sample_csv, index=False)

    _, summary = analyse_birdclef_metadata(sample_csv)
    assert summary["duplicates"]["exact_duplicate_rows"] == 1
    assert summary["duplicates"]["duplicate_filenames"] == 1
    assert summary["duplicates"]["duplicate_urls"] == 1


def test_species_selection_and_known_unfamiliar_separation() -> None:
    # Build an isolated synthetic fixture of 16 species across multiple families
    bc_rows = []
    img_rows = []
    families = [
        ("Pycnonotidae", "bulbul"),
        ("Megalaimidae", "barbet"),
        ("Dicruridae", "drongo"),
        ("Cuculidae", "cuckoo"),
        ("Sturnidae", "myna"),
        ("Alcedinidae", "kingfisher"),
        ("Muscicapidae", "flycatcher"),
        ("Phasianidae", "junglefowl"),
    ]
    for i in range(14):
        fam_name, _ = families[i % len(families)]
        code = f"sp{i:02d}"
        is_known_tier = i < 10
        bc_rows.append(
            {
                "primary_label": code,
                "common_name": f"Species {i}",
                "scientific_name": f"Genus{i} species{i}",
                "ebird_order": "Passeriformes" if i < 12 else "Galliformes",
                "ebird_family": fam_name,
                "primary_recordings": 140 if is_known_tier else 55,
                "secondary_only_recordings": 10,
                "unique_authors": 50 if is_known_tier else 25,
                "mean_rating": 4.1,
                "high_quality_recordings_ge_3_5": 100 if is_known_tier else 45,
                "india_bbox_recordings": 60 if is_known_tier else 45,
                "western_ghats_bbox_recordings": 35 if is_known_tier else 40,
                "recordings_with_coords": 135 if is_known_tier else 54,
            }
        )
        img_rows.append(
            {
                "primary_label": code,
                "query_common_name": f"Species {i}",
                "query_scientific_name": f"Genus{i} species{i}",
                "inat_taxon_id": 1000 + i,
                "total_observations": 5000,
                "research_grade_with_photos": 3000,
                "eligible_licensed_photo_obs": 1500 if is_known_tier else 400,
                "india_eligible_photo_obs": 400 if is_known_tier else 150,
                "western_ghats_eligible_photo_obs": 120 if is_known_tier else 60,
                "api_status": "VERIFIED",
            }
        )

    # Add one unverified API_ERROR species and one 0-primary-audio species
    bc_rows.append(
        {
            "primary_label": "zero01",
            "common_name": "Zero Audio",
            "scientific_name": "Zero audio",
            "ebird_order": "Passeriformes",
            "ebird_family": "Muscicapidae",
            "primary_recordings": 0,
            "secondary_only_recordings": 5,
            "unique_authors": 0,
            "mean_rating": 0.0,
            "high_quality_recordings_ge_3_5": 0,
            "india_bbox_recordings": 0,
            "western_ghats_bbox_recordings": 0,
            "recordings_with_coords": 0,
        }
    )
    img_rows.append(
        {
            "primary_label": "zero01",
            "query_common_name": "Zero Audio",
            "query_scientific_name": "Zero audio",
            "inat_taxon_id": 9998,
            "total_observations": 100,
            "research_grade_with_photos": 80,
            "eligible_licensed_photo_obs": 50,
            "india_eligible_photo_obs": 20,
            "western_ghats_eligible_photo_obs": 10,
            "api_status": "VERIFIED",
        }
    )
    img_rows.append(
        {
            "primary_label": "unver01",
            "query_common_name": "Unverified Bird",
            "query_scientific_name": "Unverified bird",
            "inat_taxon_id": None,
            "total_observations": 0,
            "research_grade_with_photos": 0,
            "eligible_licensed_photo_obs": 0,
            "india_eligible_photo_obs": 0,
            "western_ghats_eligible_photo_obs": 0,
            "api_status": "API_ERROR: timeout",
        }
    )

    matrix_df = build_species_availability_matrix(
        pd.DataFrame(bc_rows),
        pd.DataFrame(img_rows),
        initial_named_labels={"unver01", "zero01"},
    )
    scored_df, summary = select_known_and_unfamiliar_species(matrix_df, SelectionPreferences())

    assert summary["known_count"] == 10
    assert summary["unfamiliar_count"] == 4
    known_set = set(summary["selected_known"])
    unfam_set = set(summary["selected_unfamiliar"])
    assert known_set.isdisjoint(unfam_set)
    assert (
        scored_df.loc[scored_df["primary_label"] == "unver01", "selection_status"].iloc[0]
        == "UNVERIFIED"
    )
    assert (
        scored_df.loc[scored_df["primary_label"] == "zero01", "selection_status"].iloc[0]
        == "REJECTED_NO_PRIMARY_AUDIO"
    )


def test_inaturalist_api_failure_handling(tmp_path: Path) -> None:
    mock_session = MagicMock(spec=requests.Session)
    mock_session.headers = {}
    mock_session.get.side_effect = requests.Timeout("Simulated timeout")

    client = INaturalistClient(
        cache_path=tmp_path / "cache.json",
        min_interval_sec=0.0,
        timeout_sec=0.1,
        max_retries=2,
        session=mock_session,
    )
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        client.get_json("taxa", {"q": "Pycnonotus jocosus"})

    # Verify HTTP 429 retry exhaustion also fails gracefully
    resp_429 = MagicMock()
    resp_429.status_code = 429
    mock_session.get.side_effect = None
    mock_session.get.return_value = resp_429
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        client.get_json("taxa", {"q": "Psilopogon viridis"})


def test_phase2_configuration_and_verified_species_valid() -> None:
    configs = validate_project_configs(PROJECT_ROOT)
    species_cfg = configs["configs/species.yaml"]
    known_ids = species_cfg["known_species_ids"]
    unfamiliar_ids = species_cfg["holdout_unfamiliar_species_ids"]

    assert len(known_ids) == 10
    assert len(unfamiliar_ids) == 4
    assert set(known_ids).isdisjoint(set(unfamiliar_ids))
    assert len(species_cfg["species"]) == 14

    candidates_path = PROJECT_ROOT / "configs" / "species_candidates.yaml"
    assert candidates_path.is_file()
    candidates = yaml.safe_load(candidates_path.read_text(encoding="utf-8"))
    assert "candidates" in candidates and len(candidates["candidates"]) >= 14
