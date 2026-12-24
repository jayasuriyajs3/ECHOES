"""Phase 13F automated tests for Adaption guardrails, pluggable providers, metrics API, and Render compatibility."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.config import BackendSettings
from backend.app.main import create_app
from backend.app.providers.explanation import (
    AdaptionAIConfigurableExplainer,
    AdaptionLocalExplainer,
    build_explanation_provider,
    build_sanitized_evidence_context,
)
from echoes.adaption.evaluator import (
    canonical_action_family,
    compute_approach_metrics,
    verify_holdout_isolation,
)
from echoes.adaption.guardrails import validate_llm_output
from echoes.adaption.local_inference import format_echoes_instruction_prompt, inspect_adapter_bundle
from echoes.investigation.schemas import (
    EcologicalSummary,
    FusionDecision,
    ModalityPrediction,
    OpenSetDecision,
    QualityReport,
    SpeciesPrediction,
)


def _sample_context() -> dict:
    return {
        "observed_modality": "image",
        "missing_modalities": ["audio"],
        "model_evidence": {
            "top_3_candidates": [
                {"species": "Asian Koel (asikoe2)", "calibrated_prob": 0.91, "raw_prob": 0.95},
                {"species": "Black Drongo (bladro1)", "calibrated_prob": 0.05, "raw_prob": 0.03},
            ],
            "calibrated_confidence": 0.91,
            "raw_confidence": 0.95,
            "calibrated_margin_top1_vs_top2": 0.86,
            "calibrated_entropy": 0.28,
        },
        "ecological_plausibility": {
            "evaluated_candidate": "asikoe2",
            "interpretation": "INSUFFICIENT_EVIDENCE",
            "geographic_support": "INSUFFICIENT_EVIDENCE",
            "seasonal_support": "INSUFFICIENT_EVIDENCE",
            "elevation_compatibility": "NOT_PROVIDED",
            "habitat_support": "NOT_PROVIDED",
            "reference_sample_size": 10,
        },
        "missing_evidence_indicators": {"missing_counterpart_modality": "audio"},
    }


def _sample_objects():
    img_pred = ModalityPrediction(
        modality="image",
        status="OK",
        source_path="/secret/private/user/gps_photo.jpg",
        predicted_species="asikoe2",
        common_name="Asian Koel",
        scientific_name="Eudynamys scolopaceus",
        calibrated_confidence=0.91,
        raw_confidence=0.95,
        margin_top1_vs_top2=0.86,
        entropy=0.28,
        top3_predictions=[
            SpeciesPrediction(
                species_code="asikoe2",
                common_name="Asian Koel",
                scientific_name="Eudynamys scolopaceus",
                calibrated_prob=0.91,
                raw_prob=0.95,
            )
        ],
        quality=QualityReport(severity="OK", metrics={}),
    )
    fusion = FusionDecision(
        assessment="KNOWN",
        candidate_species="asikoe2",
        common_name="Asian Koel",
        scientific_name="Eudynamys scolopaceus",
        confidence=0.91,
        uncertainty_entropy=0.28,
        uncertainty_margin=0.86,
        modalities_present=["image"],
        evidence_agreement="SINGLE_MODALITY_IMAGE_ONLY",
    )
    os_dec = OpenSetDecision(
        modality="image",
        assessment="KNOWN",
        novelty_score=0.19,
        confidence_uncertainty=0.09,
        entropy_component=0.12,
        prototype_distance_component=0.21,
        calibrated_confidence=0.91,
        margin_top1_vs_top2=0.86,
        prototype_cosine_distance=0.21,
    )
    eco = EcologicalSummary(species_code="asikoe2", interpretation="INSUFFICIENT_EVIDENCE")
    return img_pred, fusion, os_dec, eco


def test_adapter_bundle_and_prompt_formatting() -> None:
    adapter_dir = PROJECT_ROOT / "models/trained/adaption/extracted"
    if adapter_dir.is_dir():
        info = inspect_adapter_bundle(adapter_dir)
        assert info["architecture"] == "Gemma3ForCausalLM"
        assert info["compatible_hf_base_model"] == "google/gemma-3-4b-pt"
        assert info["lora_r"] == 32
        assert info["lora_alpha"] == 64
        assert info["lora_tensor_count"] == 476
        assert info["requires_text_only_causal_lm_class"] is True

    rendered = format_echoes_instruction_prompt("Verify wildlife evidence.", {"observed_modality": "image"})
    assert "### System Instruction" in rendered
    assert "### Task Instruction" in rendered
    assert "### Observation Evidence Package (JSON)" in rendered


def test_scientific_guardrails_reject_contradictions_invented_species_and_bad_claims() -> None:
    ctx = _sample_context()

    good_json = json.dumps(
        {
            "assessment": "KNOWN",
            "candidate_species": "asikoe2",
            "evidence_summary": "Image classifier predicts Asian Koel (asikoe2) at calibrated confidence 0.91.",
            "uncertainty_reason": "Single-modality image only; audio missing and regional coverage insufficient.",
            "recommended_action": "LOG_KNOWN_SPECIES_WITH_METADATA_CAVEAT",
            "investigation_priority": "LOW",
        }
    )
    ok = validate_llm_output(good_json, ctx, expected_assessment="KNOWN", expected_species="asikoe2", expected_priority="LOW")
    assert ok.passed_guardrails is True

    bad_json = validate_llm_output("not json at all", ctx)
    assert not bad_json.cleaned_json_valid and not bad_json.passed_guardrails

    invented_sp = json.dumps(
        {
            "assessment": "KNOWN",
            "candidate_species": "whtkin2",
            "evidence_summary": "Detected White-throated Kingfisher (whtkin2) and Ashy Prinia (ashpri1).",
            "uncertainty_reason": "None",
            "recommended_action": "LOG_KNOWN_SPECIES_OBSERVATION",
            "investigation_priority": "LOW",
        }
    )
    inv_res = validate_llm_output(invented_sp, ctx, expected_assessment="KNOWN", expected_species="asikoe2")
    assert inv_res.unsupported_species_claim is True
    assert not inv_res.passed_guardrails

    bad_conf = json.dumps(
        {
            "assessment": "KNOWN",
            "candidate_species": "asikoe2",
            "evidence_summary": "Calibrated confidence of 0.42 supports Asian Koel.",
            "uncertainty_reason": "Single modality.",
            "recommended_action": "LOG_KNOWN_SPECIES_OBSERVATION",
            "investigation_priority": "LOW",
        }
    )
    conf_res = validate_llm_output(bad_conf, ctx, expected_assessment="KNOWN", expected_species="asikoe2")
    assert conf_res.invented_or_mismatched_confidence is True

    bad_claims = json.dumps(
        {
            "assessment": "POTENTIALLY_UNFAMILIAR",
            "candidate_species": "asikoe2",
            "evidence_summary": "Confirmed discovery of a new species! Both image and audio modalities agree, and ecology is strongly supported.",
            "uncertainty_reason": "Elevation is compatible.",
            "recommended_action": "LOG_KNOWN_SPECIES_OBSERVATION",
            "investigation_priority": "LOW",
        }
    )
    claim_res = validate_llm_output(bad_claims, ctx, expected_assessment="KNOWN", expected_species="asikoe2")
    assert claim_res.unsupported_discovery_claim is True
    assert claim_res.unsupported_ecological_claim is True
    assert claim_res.missing_evidence_error is True
    assert claim_res.override_violation is True


def test_pluggable_provider_selection_sanitization_timeout_and_fallback() -> None:
    img_pred, fusion, os_dec, eco = _sample_objects()
    sanitized = build_sanitized_evidence_context(fusion, img_pred, None, eco)
    assert "gps_photo.jpg" not in json.dumps(sanitized)
    assert sanitized["observed_modality"] == "image"

    s_det = BackendSettings(project_root=PROJECT_ROOT, explanation_provider="adaption_ai", adaption_enabled=False)
    prov = build_explanation_provider(s_det)
    text, src = prov.explain_with_provenance(fusion, "LOW", "LOG_KNOWN_SPECIES_OBSERVATION", img_pred, None, os_dec, None, eco)
    assert src == "deterministic_fallback"
    assert "Asian Koel" in text

    live_prov = AdaptionAIConfigurableExplainer("https://example.invalid/infer", "secret-token", "gemma-lora", enabled=True, timeout_sec=0.5)
    with patch("backend.app.providers.explanation.httpx.post", side_effect=TimeoutError("Timed out")):
        fb_text, fb_src = live_prov.explain_with_provenance(fusion, "LOW", "LOG_KNOWN_SPECIES_OBSERVATION", img_pred, None, os_dec, None, eco)
    assert fb_src == "deterministic_fallback"
    assert live_prov.usage_stats["runtime_fallback"] == 1
    assert "secret-token" not in fb_text

    class _BadResp:
        def raise_for_status(self): ...
        def json(self):
            return {"completion": '{"assessment":"POTENTIALLY_UNFAMILIAR","candidate_species":"ashpri1","evidence_summary":"Confirmed new species discovered!","uncertainty_reason":"none","recommended_action":"LOG_KNOWN_SPECIES_OBSERVATION","investigation_priority":"LOW"}'}

    with patch("backend.app.providers.explanation.httpx.post", return_value=_BadResp()):
        g_text, g_src = live_prov.explain_with_provenance(fusion, "LOW", "LOG_KNOWN_SPECIES_OBSERVATION", img_pred, None, os_dec, None, eco)
    assert g_src == "deterministic_fallback"
    assert live_prov.usage_stats["guardrail_rejected"] == 1
    assert "new species" not in g_text.lower() or "never" in g_text.lower()

    local_prov = AdaptionLocalExplainer(PROJECT_ROOT / "models/trained/adaption/extracted", enabled=False)
    assert local_prov.is_connected is False


def test_evaluator_metrics_holdout_isolation_and_api_endpoints(tmp_path: Path) -> None:
    holdout = PROJECT_ROOT / "datasets/adaption/input/echoes_instructions_dev_holdout.jsonl"
    finetune = PROJECT_ROOT / "datasets/adaption/final/echoes_finetune.jsonl"
    if holdout.is_file() and finetune.is_file():
        iso = verify_holdout_isolation(holdout, [finetune])
        assert iso["isolated"] is True
        assert iso["holdout_records"] == 342
        assert iso["overlaps_by_file"][finetune.name] == 0

    assert canonical_action_family("LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT") == "LOG_KNOWN_CAVEAT"
    sample_rows = [
        {
            "ok": True,
            "latency_ms": 100.0,
            "peak_vram_mb": 2500.0,
            "raw_json_valid": True,
            "cleaned_json_valid": True,
            "schema_valid": True,
            "passed_guardrails": True,
            "ref_assessment": "KNOWN",
            "ref_species": "asikoe2",
            "ref_priority_raw": "LOW",
            "ref_action": "LOG_KNOWN_SPECIES_OBSERVATION",
            "pred_assessment": "KNOWN",
            "pred_species": "asikoe2",
            "pred_priority": "LOW",
            "pred_action": "LOG_KNOWN_SPECIES_OBSERVATION",
            "parsed_json": {"investigation_priority": "LOW"},
        }
    ]
    m = compute_approach_metrics(sample_rows)
    assert m["evaluated_count"] == 1
    assert m["assessment_agreement"] == 1.0
    assert m["macro_f1"] == 1.0

    db_file = tmp_path / "phase13f_api.db"
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        inference_runtime="onnx",
        database_url=f"sqlite:///{db_file.as_posix()}",
        preload_models_on_startup=False,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r_ev = tc.get("/api/adaption/evaluation")
        assert r_ev.status_code == 200
        d = r_ev.json()["data"]
        assert d["statuses"]["dataset_adaptation_completed"] is True
        assert d["statuses"]["deterministic_fallback_active"] is True
        assert d["statuses"]["pilot_evaluation_completed"] is True
        assert d["statuses"]["full_holdout_evaluation_completed"] is False
        assert d["statuses"]["evaluation_status"] == "pilot_completed_full_pending"
        assert d["offline_evaluation"]["evaluated_records_count"] == 10
        assert d["offline_evaluation"]["pending_records_count"] == 332
        assert d["dataset_pipeline"]["original_training_examples"] == 1709
        assert d["dataset_pipeline"]["enhanced_records_accepted"] == 207
        assert d["dataset_pipeline"]["rejected_records_excluded"] == 2202

        r_met = tc.get("/api/adaption/metrics")
        assert r_met.status_code == 200
        assert "ADAPTION_API_KEY" not in r_met.text
