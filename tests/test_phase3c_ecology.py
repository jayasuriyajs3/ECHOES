"""Phase 3C automated tests covering GBIF ecology, leakage isolation, soundscapes, and registry preservation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ecology.ecological_cleaner import (  # noqa: E402
    clean_ecological_dataframe,
    load_inaturalist_overlap_index,
)
from echoes.ecology.gbif_client import GBIFClient, SamplingStratum
from echoes.ecology.plausibility import (
    HOLDOUT_UNFAMILIAR_SPECIES,
    EcologicalPlausibilityLookup,
    PlausibilityCriteria,
)
from echoes.ecology.species_profiles import generate_species_profiles
from echoes.ingestion.soundscapes import select_representative_soundscapes


class _MockResponse:
    def __init__(self, status_code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _MockSession:
    def __init__(self, routes: dict[tuple[str, int], dict[str, Any]]) -> None:
        self.headers: dict[str, str] = {}
        self.routes = routes
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float = 10.0) -> _MockResponse:
        self.calls.append((url, params))
        endpoint = url.split("/v1")[-1]
        offset = int((params or {}).get("offset", 0))
        if (endpoint, offset) in self.routes:
            return _MockResponse(200, self.routes[(endpoint, offset)])
        if (endpoint, 0) in self.routes and offset == 0:
            return _MockResponse(200, self.routes[(endpoint, 0)])
        return _MockResponse(200, {"results": [], "count": 0, "endOfRecords": True})


def test_gbif_taxonomic_resolution_and_uncertain_flag(tmp_path: Path) -> None:
    routes = {
        ("/species/match", 0): {
            "usageKey": 2488948,
            "scientificName": "Oriolus xanthornus (Linnaeus, 1758)",
            "canonicalName": "Oriolus xanthornus",
            "matchType": "EXACT",
            "confidence": 99,
            "status": "ACCEPTED",
            "order": "Passeriformes",
            "family": "Oriolidae",
        },
        ("/species/2488948", 0): {
            "key": 2488948,
            "canonicalName": "Oriolus xanthornus",
            "scientificName": "Oriolus xanthornus (Linnaeus, 1758)",
            "rank": "SPECIES",
            "order": "Passeriformes",
            "family": "Oriolidae",
            "genus": "Oriolus",
        },
        ("/species/2488948/synonyms", 0): {
            "results": [{"canonicalName": "Coracias xanthornus"}],
            "endOfRecords": True,
        },
    }
    session = _MockSession(routes)
    client = GBIFClient(cache_dir=tmp_path / "cache", min_interval_seconds=0.0, session=session)  # type: ignore[arg-type]
    resolved = client.resolve_species("blhori1", "Oriolus xanthornus", "Black-hooded Oriole")
    assert resolved["gbif_accepted_taxon_key"] == 2488948
    assert resolved["uncertain_match"] is False
    assert "Coracias xanthornus" in resolved["synonyms"]

    # Second call hits disk cache cleanly without extra HTTP calls
    prev_requests = client.stats["api_requests"]
    _ = client.resolve_species("blhori1", "Oriolus xanthornus", "Black-hooded Oriole")
    assert client.stats["api_requests"] == prev_requests
    assert client.stats["cache_hits"] >= 3


def test_gbif_uncertain_fuzzy_match_is_flagged(tmp_path: Path) -> None:
    routes = {
        ("/species/match", 0): {
            "usageKey": 999999,
            "canonicalName": "Something different",
            "matchType": "FUZZY",
            "confidence": 72,
            "status": "DOUBTFUL",
        },
        ("/species/999999", 0): {"key": 999999, "canonicalName": "Something different"},
        ("/species/999999/synonyms", 0): {"results": [], "endOfRecords": True},
    }
    session = _MockSession(routes)
    client = GBIFClient(cache_dir=tmp_path / "cache", min_interval_seconds=0.0, session=session)  # type: ignore[arg-type]
    resolved = client.resolve_species("test1", "Oriolus xanthornus", "Test Bird")
    assert resolved["uncertain_match"] is True
    assert any("FUZZY" in r for r in resolved["uncertain_reasons"])


def test_gbif_pagination_and_caching(tmp_path: Path) -> None:
    routes = {
        ("/occurrence/search", 0): {
            "count": 4,
            "endOfRecords": False,
            "results": [{"key": 1}, {"key": 2}],
        },
        ("/occurrence/search", 2): {
            "count": 4,
            "endOfRecords": True,
            "results": [{"key": 3}, {"key": 4}],
        },
    }
    session = _MockSession(routes)
    client = GBIFClient(cache_dir=tmp_path / "cache", min_interval_seconds=0.0, session=session)  # type: ignore[arg-type]
    stratum = SamplingStratum("test", {"country": "IN"}, target_count=4, approximation_note="test")
    rows, total = client.fetch_stratum_occurrences(taxon_key=123, stratum=stratum, page_size=2)
    assert total == 4
    assert [r["key"] for r in rows] == [1, 2, 3, 4]


def test_ecological_cleaner_validation_duplicates_missing_and_inat_overlap(tmp_path: Path) -> None:
    inat_manifest = tmp_path / "image_manifest.csv"
    pd.DataFrame(
        [
            {
                "observation_id": 15161461,
                "observation_url": "https://www.inaturalist.org/observations/15161461",
            }
        ]
    ).to_csv(inat_manifest, index=False)
    overlap_idx = load_inaturalist_overlap_index(inat_manifest)

    raw_df = pd.DataFrame(
        [
            # 1. Valid record inside Nilgiris, missing elevation and habitat
            {
                "gbif_occurrence_id": 1001,
                "species_code": "blhori1",
                "scientific_name": "Oriolus xanthornus",
                "accepted_scientific_name": "Oriolus xanthornus",
                "raw_scientific_name": "Oriolus xanthornus",
                "accepted_taxon_key": 2488948,
                "country_code": "IN",
                "state": "Tamil Nadu",
                "latitude": 11.4,
                "longitude": 76.7,
                "coordinate_uncertainty": 100.0,
                "elevation": None,
                "habitat": None,
                "observation_date": "2023-02-14",
                "month": 2,
                "year": 2023,
                "basis_of_record": "HUMAN_OBSERVATION",
                "occurrence_status": "PRESENT",
                "data_quality_issues": None,
                "original_occurrence_identifier": "obs-1001",
                "references_url": None,
                "catalog_number": None,
                "captive_cultivated_flag": False,
            },
            # 2. Duplicate GBIF ID
            {
                "gbif_occurrence_id": 1001,
                "species_code": "blhori1",
                "scientific_name": "Oriolus xanthornus",
                "accepted_scientific_name": "Oriolus xanthornus",
                "raw_scientific_name": "Oriolus xanthornus",
                "accepted_taxon_key": 2488948,
                "country_code": "IN",
                "state": "Tamil Nadu",
                "latitude": 11.4,
                "longitude": 76.7,
                "coordinate_uncertainty": 100.0,
                "elevation": None,
                "habitat": None,
                "observation_date": "2023-02-14",
                "month": 2,
                "year": 2023,
                "basis_of_record": "HUMAN_OBSERVATION",
                "occurrence_status": "PRESENT",
                "data_quality_issues": None,
                "original_occurrence_identifier": "obs-1001",
                "references_url": None,
                "catalog_number": None,
                "captive_cultivated_flag": False,
            },
            # 3. Duplicate underlying observation (distinct gbif_id, same species+date+coords)
            {
                "gbif_occurrence_id": 1002,
                "species_code": "blhori1",
                "scientific_name": "Oriolus xanthornus",
                "accepted_scientific_name": "Oriolus xanthornus",
                "raw_scientific_name": "Oriolus xanthornus",
                "accepted_taxon_key": 2488948,
                "country_code": "IN",
                "state": "Tamil Nadu",
                "latitude": 11.40001,
                "longitude": 76.70001,
                "coordinate_uncertainty": 50.0,
                "elevation": None,
                "habitat": None,
                "observation_date": "2023-02-14",
                "month": 2,
                "year": 2023,
                "basis_of_record": "HUMAN_OBSERVATION",
                "occurrence_status": "PRESENT",
                "data_quality_issues": None,
                "original_occurrence_identifier": "obs-1002",
                "references_url": None,
                "catalog_number": None,
                "captive_cultivated_flag": False,
            },
            # 4. Missing coordinates
            {
                "gbif_occurrence_id": 1003,
                "species_code": "blhori1",
                "scientific_name": "Oriolus xanthornus",
                "accepted_scientific_name": "Oriolus xanthornus",
                "raw_scientific_name": "Oriolus xanthornus",
                "accepted_taxon_key": 2488948,
                "country_code": "IN",
                "latitude": None,
                "longitude": None,
                "occurrence_status": "PRESENT",
            },
            # 5. Country-coordinate mismatch (country IN, coords in Europe)
            {
                "gbif_occurrence_id": 1004,
                "species_code": "blhori1",
                "scientific_name": "Oriolus xanthornus",
                "accepted_scientific_name": "Oriolus xanthornus",
                "raw_scientific_name": "Oriolus xanthornus",
                "accepted_taxon_key": 2488948,
                "country_code": "IN",
                "latitude": 48.8,
                "longitude": 2.3,
                "occurrence_status": "PRESENT",
            },
            # 6. iNaturalist downloaded image overlap -> must be excluded
            {
                "gbif_occurrence_id": 1005,
                "species_code": "blhori1",
                "scientific_name": "Oriolus xanthornus",
                "accepted_scientific_name": "Oriolus xanthornus",
                "raw_scientific_name": "Oriolus xanthornus",
                "accepted_taxon_key": 2488948,
                "country_code": "IN",
                "latitude": 12.85,
                "longitude": 77.50,
                "observation_date": "2018-08-05",
                "month": 8,
                "occurrence_status": "PRESENT",
                "references_url": "https://www.inaturalist.org/observations/15161461",
            },
        ]
    )

    cleaned, excluded, report = clean_ecological_dataframe(
        raw_df=raw_df,
        taxonomy_map={"blhori1": {"gbif_accepted_taxon_key": 2488948}},
        inat_overlap_index=overlap_idx,
    )
    assert len(cleaned) == 1
    assert int(cleaned.iloc[0]["gbif_occurrence_id"]) == 1001
    assert "missing_elevation" in str(cleaned.iloc[0]["quality_flags"])
    assert pd.isna(cleaned.iloc[0]["elevation"])
    assert len(excluded) == 5
    reasons = report["exclusion_reason_counts"]
    assert reasons["duplicate_gbif_id"] == 1
    assert reasons["duplicate_underlying_observation"] == 1
    assert reasons["missing_coordinates"] == 1
    assert reasons["country_coordinate_conflict"] == 1
    assert reasons["inaturalist_image_overlap"] == 1


def test_species_profiles_and_unfamiliar_isolation_and_insufficient_evidence(tmp_path: Path) -> None:
    species_list = [
        {"primary_label": "blhori1", "role": "KNOWN", "common_name": "Black-hooded Oriole", "scientific_name": "Oriolus xanthornus"},
        {"primary_label": "ashpri1", "role": "HOLDOUT_UNFAMILIAR", "common_name": "Ashy Prinia", "scientific_name": "Prinia socialis"},
    ]
    rows = []
    for i in range(40):
        rows.append(
            {
                "gbif_occurrence_id": 2000 + i,
                "species_code": "blhori1",
                "state": "Tamil Nadu",
                "latitude": 11.4 + (i % 5) * 0.02,
                "longitude": 76.7 + (i % 5) * 0.02,
                "coordinate_uncertainty": 50.0,
                "elevation": None,
                "habitat": None,
                "observation_date": "2023-03-10",
                "month": 3,
                "is_within_western_ghats_bbox": True,
                "is_within_nilgiris_bbox": True,
            }
        )
    for i in range(40):
        rows.append(
            {
                "gbif_occurrence_id": 3000 + i,
                "species_code": "ashpri1",
                "state": "Kerala",
                "latitude": 10.5,
                "longitude": 76.2,
                "coordinate_uncertainty": 50.0,
                "elevation": 800.0,
                "habitat": "scrub",
                "observation_date": "2023-04-10",
                "month": 4,
                "is_within_western_ghats_bbox": True,
                "is_within_nilgiris_bbox": False,
            }
        )
    cleaned_df = pd.DataFrame(rows)
    res = generate_species_profiles(species_list, cleaned_df, metadata_dir=tmp_path)

    assert "blhori1" in res["known_profiles"]
    assert "ashpri1" not in res["known_profiles"]
    assert "ashpri1" in res["unfamiliar_profiles"]

    lookup = EcologicalPlausibilityLookup.from_metadata_dir(tmp_path, allow_unfamiliar_posthoc=False)
    # Known species in Nilgiris March without elevation/habitat -> SUPPORTED (not rejected for missing elevation/habitat)
    known_res = lookup.assess("blhori1", latitude=11.42, longitude=76.72, month=3, elevation=1200.0, habitat="forest")
    assert known_res.interpretation == "SUPPORTED"
    assert known_res.elevation_compatibility == "INSUFFICIENT_EVIDENCE"
    assert known_res.habitat_support == "INSUFFICIENT_EVIDENCE"

    # Held-out unfamiliar species must remain blocked during operational evaluation
    unfam_blocked = lookup.assess("ashpri1", latitude=10.5, longitude=76.2, month=4)
    assert unfam_blocked.interpretation == "INSUFFICIENT_EVIDENCE"
    assert unfam_blocked.geographic_support == "WITHHELD_HELD_OUT_SPECIES"

    # Insufficient coordinates + month -> INSUFFICIENT_EVIDENCE
    insuff = lookup.assess("blhori1", latitude=None, longitude=None, month=None)
    assert insuff.interpretation == "INSUFFICIENT_EVIDENCE"


def test_soundscape_selection_preserves_existing_and_adds_known_species() -> None:
    df = pd.DataFrame(
        [
            {"filename": "f1.flac", "has_known_species": False, "has_unfamiliar_species": False, "has_temporal_overlap": False, "site_id": "A", "known_species_count": 0, "unfamiliar_species_count": 0, "overlap_pair_count": 0, "annotation_box_count": 2},
            {"filename": "f2.flac", "has_known_species": True, "has_unfamiliar_species": False, "has_temporal_overlap": True, "site_id": "B", "known_species_count": 1, "unfamiliar_species_count": 0, "overlap_pair_count": 1, "annotation_box_count": 5},
        ]
    )
    selected = select_representative_soundscapes(
        df,
        target_count=1,
        existing_selected={"f1.flac"},
        include_all_known=True,
    )
    assert set(selected.loc[selected["selected_for_download"], "filename"]) == {"f1.flac", "f2.flac"}


def test_existing_registry_preserved_after_phase3c() -> None:
    root = Path(__file__).resolve().parent.parent
    reg_path = root / "datasets" / "metadata" / "dataset_registry.csv"
    if not reg_path.exists():
        pytest.skip("dataset_registry.csv not present in test workspace")
    reg_df = pd.read_csv(reg_path, low_memory=False)
    assert len(reg_df) >= 5842
    assert (reg_df["observation_role"] == "QUARANTINED").sum() >= 5
    # Once Phase 3D splits exist, conflicting/quarantined items must have split_status=QUARANTINE
    if (root / "datasets" / "splits" / "split_summary.json").is_file():
        assert (reg_df.loc[reg_df["observation_role"] == "QUARANTINED", "split_status"] == "QUARANTINE").all()
    # Unfamiliar species media remain strictly marked UNFAMILIAR_EVALUATION
    unfam_mask = reg_df["species_code"].isin(HOLDOUT_UNFAMILIAR_SPECIES) & (reg_df["dataset_purpose"] == "SPECIES_RECOGNITION")
    assert int(unfam_mask.sum()) == 0
