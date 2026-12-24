"""Automated test suite for Phase 4D OOF evidence & Adaption dataset integrity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.verification import (
    KNOWN_SPECIES_EXPECTED,
    UNFAMILIAR_SPECIES,
    verify_oof_splits_and_leakage,
)


def _require_phase4d_outputs() -> None:
    req = [
        PROJECT_ROOT / "reports" / "phase4d_leakage_audit.json",
        PROJECT_ROOT / "datasets" / "adaption" / "input" / "image_oof_evidence.csv",
        PROJECT_ROOT / "datasets" / "adaption" / "input" / "audio_oof_evidence.csv",
        PROJECT_ROOT / "datasets" / "adaption" / "input" / "combined_oof_evidence.jsonl",
        PROJECT_ROOT / "datasets" / "adaption" / "input" / "echoes_real_instructions.jsonl",
        PROJECT_ROOT / "datasets" / "adaption" / "audit" / "instruction_provenance.csv",
    ]
    missing = [str(p) for p in req if not p.is_file()]
    if missing:
        pytest.fail(f"Phase 4D output artifacts missing: {missing}")


def test_oof_split_leakage_audit_passes() -> None:
    audit = verify_oof_splits_and_leakage(PROJECT_ROOT)
    assert audit["status"] == "PASS"
    assert audit["critical_failures"] == []
    assert audit["counts"]["image_unique_observations"] == 1042
    assert audit["counts"]["audio_unique_observations"] == 1009
    assert audit["counts"]["combined_total_oof_observations"] == 2051
    assert audit["isolation_checks"]["forbidden_overlap_count"] == 0
    assert audit["isolation_checks"]["unfamiliar_species_count"] == 0
    assert audit["isolation_checks"]["image_split_group_crossings"] == 0
    assert audit["isolation_checks"]["image_duplicate_group_crossings"] == 0
    assert audit["isolation_checks"]["audio_split_group_crossings"] == 0
    assert audit["isolation_checks"]["audio_duplicate_group_crossings"] == 0
    assert audit["isolation_checks"]["audio_contributor_crossings"] == 0


def test_image_and_audio_oof_evidence_completeness() -> None:
    _require_phase4d_outputs()
    img_oof = pd.read_csv(PROJECT_ROOT / "datasets" / "adaption" / "input" / "image_oof_evidence.csv", low_memory=False)
    aud_oof = pd.read_csv(PROJECT_ROOT / "datasets" / "adaption" / "input" / "audio_oof_evidence.csv", low_memory=False)

    assert len(img_oof) == 1042
    assert img_oof["observation_id"].nunique() == 1042
    assert len(aud_oof) == 1009
    assert aud_oof["observation_id"].nunique() == 1009

    # Inner validation fold must always differ from outer evaluation fold
    assert (img_oof["oof_fold_id"] != img_oof["inner_val_fold_id"]).all()
    assert (aud_oof["oof_fold_id"] != aud_oof["inner_val_fold_id"]).all()

    # Positive temperatures and valid probabilities
    assert (img_oof["inner_fitted_temperature"] > 0.0).all()
    assert (aud_oof["inner_fitted_temperature"] > 0.0).all()
    assert img_oof["calibrated_confidence"].between(0.0, 1.0).all()
    assert aud_oof["calibrated_confidence"].between(0.0, 1.0).all()

    # Fold-specific audio normalization statistics differ slightly across folds (strictly fold-local)
    fold_means = aud_oof.groupby("oof_fold_id")["fold_norm_mean"].first()
    assert fold_means.nunique() >= 4


def test_audio_segment_disagreement_bounds() -> None:
    _require_phase4d_outputs()
    aud_oof = pd.read_csv(PROJECT_ROOT / "datasets" / "adaption" / "input" / "audio_oof_evidence.csv", low_memory=False)
    assert (aud_oof["num_usable_segments"] >= 1).all()
    assert aud_oof["segment_agreement_ratio"].between(0.0, 1.0).all()
    assert aud_oof["segment_disagreement_score"].between(0.0, 1.0).all()


def test_combined_oof_evidence_predicted_species_ecology_and_no_gps() -> None:
    _require_phase4d_outputs()
    comb_path = PROJECT_ROOT / "datasets" / "adaption" / "input" / "combined_oof_evidence.jsonl"
    records = [json.loads(line) for line in comb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 2051

    seen_ids = set()
    for r in records:
        seen_ids.add(r["observation_id"])
        assert "latitude" not in r and "longitude" not in r
        assert r["predicted_species"] in KNOWN_SPECIES_EXPECTED
        assert r["ground_truth_species"] in KNOWN_SPECIES_EXPECTED
        # Ecological lookup MUST evaluate predicted_species, never ground_truth_species on mispredictions
        assert r["ecological_evidence"]["species_code"] == r["predicted_species"]
        assert r["ecological_evidence"]["interpretation"] in {"SUPPORTED", "UNUSUAL", "INSUFFICIENT_EVIDENCE"}
    assert len(seen_ids) == 2051


def test_adaption_instruction_dataset_schema_and_hygiene() -> None:
    _require_phase4d_outputs()
    jsonl_path = PROJECT_ROOT / "datasets" / "adaption" / "input" / "echoes_real_instructions.jsonl"
    csv_path = PROJECT_ROOT / "datasets" / "adaption" / "input" / "echoes_real_instructions.csv"
    prov_path = PROJECT_ROOT / "datasets" / "adaption" / "audit" / "instruction_provenance.csv"

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    csv_df = pd.read_csv(csv_path, low_memory=False)
    prov_df = pd.read_csv(prov_path, low_memory=False)

    assert len(rows) == 2051
    assert len(csv_df) == 2051
    assert len(prov_df) == 2051
    assert list(csv_df.columns) == ["prompt", "context", "completion"]

    required_completion_keys = {
        "assessment",
        "candidate_species",
        "evidence_summary",
        "uncertainty_reason",
        "recommended_action",
        "investigation_priority",
    }
    def _reject_nonstandard_const(val: str) -> None:
        raise ValueError(f"Invalid non-standard JSON constant: {val}")

    contexts = []
    for i, r in enumerate(rows):
        assert set(r.keys()) == {"prompt", "context", "completion"}
        assert isinstance(r["prompt"], str) and len(r["prompt"]) > 20
        ctx = json.loads(r["context"], parse_constant=_reject_nonstandard_const)
        comp = json.loads(r["completion"], parse_constant=_reject_nonstandard_const)
        assert required_completion_keys.issubset(set(comp.keys()))
        assert comp["assessment"] in {"KNOWN", "POTENTIALLY_UNFAMILIAR", "NOISE", "AMBIGUOUS"}
        assert comp["candidate_species"] in KNOWN_SPECIES_EXPECTED

        # Zero ID, path, ground-truth key, or unfamiliar species leakage
        oid = str(prov_df.iloc[i]["observation_id"])
        assert oid not in r["context"]
        assert oid not in r["completion"]
        assert "ground_truth" not in ctx
        assert "correct" not in ctx
        assert "latitude" not in r["context"]
        assert "longitude" not in r["context"]
        for unfam in UNFAMILIAR_SPECIES:
            assert unfam not in r["context"]
            assert unfam not in r["completion"]
        contexts.append(r["context"])

    assert len(set(contexts)) == 2051


def test_adaption_dev_holdout_group_isolation() -> None:
    _require_phase4d_outputs()
    prov_df = pd.read_csv(
        PROJECT_ROOT / "datasets" / "adaption" / "audit" / "instruction_provenance.csv",
        low_memory=False,
    )
    train_groups = set(prov_df[prov_df["adaption_dev_split"] == "adaption_train"]["split_group_id"].astype(str))
    eval_groups = set(prov_df[prov_df["adaption_dev_split"] == "adaption_eval_holdout"]["split_group_id"].astype(str))
    assert len(train_groups & eval_groups) == 0
    assert len(prov_df[prov_df["adaption_dev_split"] == "adaption_train"]) >= 1600
    assert len(prov_df[prov_df["adaption_dev_split"] == "adaption_eval_holdout"]) >= 250


def test_phase4a_4b_4c_artifacts_untouched_and_unfamiliar_excluded() -> None:
    _require_phase4d_outputs()
    assert (PROJECT_ROOT / "models" / "trained" / "image_baseline" / "best_model.pt").is_file()
    assert (PROJECT_ROOT / "models" / "trained" / "audio_baseline" / "best_model.pt").is_file()
    assert (PROJECT_ROOT / "models" / "calibrated" / "calibration_config.json").is_file()

    prov_df = pd.read_csv(
        PROJECT_ROOT / "datasets" / "adaption" / "audit" / "instruction_provenance.csv",
        low_memory=False,
    )
    oof_ids = set(prov_df["observation_id"].astype(str))
    for fname in [
        "image_validation.csv",
        "image_test.csv",
        "image_unfamiliar_eval.csv",
        "audio_validation.csv",
        "audio_test.csv",
        "audio_unfamiliar_eval.csv",
    ]:
        p = PROJECT_ROOT / "datasets" / "splits" / fname
        if p.is_file():
            forbidden_ids = set(pd.read_csv(p, usecols=["observation_id"])["observation_id"].astype(str))
            assert len(oof_ids & forbidden_ids) == 0, f"Leakage with {fname}"


def test_upload_export_excludes_holdout_and_preserves_archive() -> None:
    _require_phase4d_outputs()
    up_jsonl = PROJECT_ROOT / "datasets" / "adaption" / "upload" / "echoes_training.jsonl"
    up_csv = PROJECT_ROOT / "datasets" / "adaption" / "upload" / "echoes_training.csv"
    holdout_jsonl = PROJECT_ROOT / "datasets" / "adaption" / "input" / "echoes_instructions_dev_holdout.jsonl"
    arch_dir = PROJECT_ROOT / "datasets" / "adaption" / "archive_v1"

    assert up_jsonl.is_file() and up_csv.is_file()
    assert arch_dir.is_dir() and (arch_dir / "instruction_provenance.csv").is_file()

    def _reject_nan(val: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {val}")

    up_rows = [json.loads(line, parse_constant=_reject_nan) for line in up_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    holdout_rows = [json.loads(line, parse_constant=_reject_nan) for line in holdout_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    up_df = pd.read_csv(up_csv, low_memory=False)

    assert len(up_rows) == 1709
    assert len(up_df) == 1709
    assert len(holdout_rows) == 342
    assert list(up_df.columns) == ["prompt", "context", "completion"]

    up_contexts = {r["context"] for r in up_rows}
    holdout_contexts = {r["context"] for r in holdout_rows}
    assert len(up_contexts) == 1709
    assert len(up_contexts & holdout_contexts) == 0
    assert len({r["prompt"] for r in up_rows}) >= 4


def test_ecological_missing_coverage_returns_insufficient_evidence_not_unusual() -> None:
    from echoes.ecology.plausibility import EcologicalPlausibilityLookup

    lookup = EcologicalPlausibilityLookup.from_metadata_dir(
        PROJECT_ROOT / "datasets" / "metadata", allow_unfamiliar_posthoc=False
    )
    # Outside India (e.g., Southeast Asia) -> missing reference coverage => INSUFFICIENT_EVIDENCE, NOT UNUSUAL
    out_india = lookup.assess("asikoe2", latitude=3.14, longitude=101.68, month=None)
    assert out_india.geographic_support == "INSUFFICIENT_EVIDENCE"
    assert out_india.interpretation == "INSUFFICIENT_EVIDENCE"

    # Resident species inside Western Ghats in December (sparse monthly sample due to quarterly GBIF sampling,
    # yet verified Dec sightings + strong Q4 representation) -> SUPPORTED, NOT false UNUSUAL
    dec_wg = lookup.assess("blhori1", latitude=11.4, longitude=76.7, month=12)
    assert dec_wg.geographic_support == "SUPPORTED"
    assert dec_wg.seasonal_support == "SUPPORTED"
    assert dec_wg.interpretation == "SUPPORTED"

