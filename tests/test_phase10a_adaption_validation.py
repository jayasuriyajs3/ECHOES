"""Phase 10A tests for Adaption AI dataset validation, provenance isolation & API metrics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.config import BackendSettings
from backend.app.main import create_app
from echoes.adaption.validator import (
    PLATFORM_METADATA,
    VALID_ASSESSMENTS,
    validate_adaption_dataset,
    validate_single_record,
)


def _sample_context(assess_eco: str = "SUPPORTED", elevation: str = "NOT_PROVIDED") -> dict:
    return {
        "observed_modality": "image",
        "missing_modalities": ["audio"],
        "model_evidence": {
            "top_3_candidates": [
                {"species": "Asian Koel (asikoe2)", "calibrated_prob": 0.91, "raw_prob": 0.93},
                {"species": "House Crow (houcro1)", "calibrated_prob": 0.05, "raw_prob": 0.04},
                {"species": "Black Drongo (bladro1)", "calibrated_prob": 0.02, "raw_prob": 0.01},
            ],
            "calibrated_confidence": 0.91,
            "raw_confidence": 0.93,
            "calibrated_margin_top1_vs_top2": 0.86,
            "calibrated_entropy": 0.35,
        },
        "ecological_plausibility": {
            "evaluated_candidate": "asikoe2",
            "interpretation": assess_eco,
            "elevation_compatibility": elevation,
        },
    }


def test_validator_catches_bad_json_labels_claims_duplicates_and_holdout() -> None:
    ctx_obj = _sample_context(assess_eco="INSUFFICIENT_EVIDENCE")
    ctx_str = json.dumps(ctx_obj)
    orig_comp = json.dumps(
        {
            "assessment": "KNOWN",
            "candidate_species": "asikoe2",
            "evidence_summary": "Baseline valid.",
            "uncertainty_reason": "None",
            "recommended_action": "LOG_KNOWN_SPECIES_OBSERVATION",
            "investigation_priority": "LOW",
        }
    )
    orig_by_ctx = {ctx_str: {"prompt": "p", "context": ctx_str, "completion": orig_comp}}
    holdout_set = {json.dumps(_sample_context(assess_eco="SUPPORTED"))}

    # 1. Clean canonicalizable record -> ACCEPTED
    seen: set[str] = set()
    ok_row = {
        "prompt": "Verify",
        "context": ctx_str,
        "original_context": ctx_str,
        "expand_row_source": None,
        "enhanced_completion": json.dumps(
            {
                "assessment": "KNOWN",
                "candidate_species": "Asian Koel (asikoe2)",
                "evidence_summary": "Calibrated confidence of 0.910 supports Asian Koel.",
                "uncertainty_reason": "Single modality (audio unrecorded).",
                "recommended_action": "Log observation",
                "investigation_priority": "Low",
            }
        ),
    }
    res_ok = validate_single_record(0, ok_row, orig_by_ctx, holdout_set, seen)
    assert res_ok["status"] == "ACCEPTED"
    assert json.loads(res_ok["validated_entry"]["completion"])["candidate_species"] == "asikoe2"

    # 2. Duplicate record caught cleanly
    res_dup = validate_single_record(1, ok_row, orig_by_ctx, holdout_set, seen)
    assert res_dup["status"] == "REJECTED"
    assert "duplicate_record" in res_dup["rejection_reasons"]

    # 3. Unsupported claim + contradictory modality + invented elevation + label flip
    bad_row = {
        "prompt": "Verify",
        "context": ctx_str,
        "original_context": ctx_str,
        "expand_row_source": None,
        "enhanced_completion": json.dumps(
            {
                "assessment": "AMBIGUOUS",
                "candidate_species": "asikoe2",
                "evidence_summary": (
                    "Confirmed new species discovered at 1400 meters; "
                    "both image and audio agree despite calibrated confidence of 0.120."
                ),
                "uncertainty_reason": "Ecological contradiction",
                "recommended_action": "LOG_KNOWN_SPECIES_OBSERVATION",
                "investigation_priority": "3",
            }
        ),
    }
    res_bad = validate_single_record(2, bad_row, orig_by_ctx, holdout_set, set())
    reasons = set(res_bad["rejection_reasons"])
    assert res_bad["status"] == "REJECTED"
    assert "unsupported_scientific_claim" in reasons
    assert "missing_modality_contradiction" in reasons
    assert "invented_elevation_metadata" in reasons
    assert "invented_or_mismatched_confidence_in_text" in reasons
    assert "assessment_label_changed:KNOWN_to_AMBIGUOUS" in reasons
    assert "contradictory_auto_log_for_ambiguous" in reasons

    # 4. Holdout leakage detection
    leak_ctx = next(iter(holdout_set))
    res_leak = validate_single_record(
        3,
        {
            "prompt": "p",
            "context": leak_ctx,
            "original_context": leak_ctx,
            "expand_row_source": None,
            "enhanced_completion": "{bad json",
        },
        orig_by_ctx,
        holdout_set,
        set(),
    )
    assert "holdout_leakage_detected" in res_leak["rejection_reasons"]
    assert "invalid_json_enhanced_completion" in res_leak["rejection_reasons"]

    # 5. Domain-specific synthetic excluded cleanly
    res_dom = validate_single_record(
        4,
        {"prompt": "MCQ chemistry", "expand_row_source": "domain-specific", "enhanced_completion": "Answer B"},
        orig_by_ctx,
        holdout_set,
        set(),
    )
    assert res_dom["status"] == "REJECTED"
    assert "unrelated_science_domain_synthetic" in res_dom["rejection_reasons"]


def test_real_adaption_validation_artifacts_and_holdout_isolation() -> None:
    validated_dir = PROJECT_ROOT / "datasets" / "adaption" / "validated"
    val_jsonl = validated_dir / "echoes_validated.jsonl"
    rej_jsonl = validated_dir / "echoes_rejected.jsonl"
    summary_json = validated_dir / "validation_summary.json"
    prov_csv = validated_dir / "training_provenance.csv"

    assert val_jsonl.is_file()
    assert rej_jsonl.is_file()
    assert summary_json.is_file()
    assert prov_csv.is_file()
    assert (PROJECT_ROOT / "reports" / "adaption_validation_report.md").is_file()
    assert (PROJECT_ROOT / "reports" / "adaption_validation_summary.json").is_file()

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    lm = summary["locally_measured_metrics"]
    assert summary["adaption_inference_model_connected"] is False
    assert summary["fine_tuning_started"] is False
    assert lm["total_adapted_records"] == 2409
    assert lm["holdout_leakage_count"] == 0
    assert lm["context_modified_count"] == 0
    assert lm["synthetic_record_acceptance_rate"] == 0.0
    assert lm["accepted_records"] + lm["rejected_records"] == 2409

    # Verify strict JSON & schema invariants on every validated row
    val_lines = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(val_lines) == lm["accepted_records"]
    for row in val_lines:
        assert {"prompt", "context", "completion"}.issubset(row.keys())
        comp = json.loads(row["completion"])
        assert comp["assessment"] in VALID_ASSESSMENTS
        assert comp["investigation_priority"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert isinstance(comp["candidate_species"], str) and len(comp["candidate_species"]) >= 6

    prov_df = pd.read_csv(prov_csv)
    assert len(prov_df) == 2409
    assert int(prov_df["holdout_leakage"].sum()) == 0
    assert (
        prov_df[prov_df["source_type"] == "domain-specific"]["validation_status"] == "REJECTED"
    ).all()


def test_adaption_metrics_endpoint_and_model_info_integration(tmp_path: Path) -> None:
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{(tmp_path / 'api_adaption.db').as_posix()}",
        preload_models_on_startup=True,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r_m = tc.get("/api/adaption/metrics")
        assert r_m.status_code == 200
        d = r_m.json()["data"]
        assert d["available"] is True
        assert d["adaption_ai_connected"] is False
        assert d["adaption_inference_model_connected"] is False
        assert d["platform_reported_metrics"]["platform_reported_adapted_quality_score"] == (
            PLATFORM_METADATA["platform_reported_adapted_quality_score"]
        )
        assert d["locally_measured_metrics"]["total_adapted_records"] == 2409
        assert d["locally_measured_metrics"]["holdout_leakage_count"] == 0

        r_mi = tc.get("/api/model-info")
        assert r_mi.status_code == 200
        ep = r_mi.json()["data"]["explanation_provider"]
        assert ep["adaption_ai_connected"] is False
        assert ep["adaption_dataset_validation"]["available"] is True
