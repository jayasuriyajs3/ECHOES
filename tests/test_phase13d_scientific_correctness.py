"""Phase 13D automated regression tests for scientific correctness and evidence presentation."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.services.presentation import (
    RECOMMENDATION_LABELS,
    build_alert_title,
    format_ecological_summary_prose,
    format_recommendation,
    has_cross_modal_disagreement,
    is_margin_applicable,
    present_investigation_outcome,
)
from echoes.investigation.engine import DeterministicEvidenceExplainer
from echoes.investigation.schemas import (
    AudioSegmentStats,
    EcologicalSummary,
    FusionDecision,
    ModalityPrediction,
    OpenSetDecision,
    QualityReport,
    SpeciesPrediction,
)


def _make_pred(
    modality: str,
    code: str,
    common: str,
    sci: str,
    conf: float,
    status: str = "OK",
    usable_segments: int | None = None,
    consistency: float | None = None,
) -> ModalityPrediction:
    seg_stats = None
    if modality == "audio" and usable_segments is not None:
        seg_stats = AudioSegmentStats(
            total_segments=max(usable_segments, 1),
            usable_non_silent_segments=usable_segments,
            silent_segments=0,
            segment_agreement_ratio=consistency if consistency is not None else 1.0,
            has_segment_disagreement=bool(usable_segments > 1 and (consistency or 1.0) < 0.75),
        )
    return ModalityPrediction(
        modality=modality,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        predicted_species=code,
        common_name=common,
        scientific_name=sci,
        calibrated_confidence=conf,
        raw_confidence=min(0.99, conf + 0.04),
        margin_top1_vs_top2=0.45,
        entropy=0.42,
        top3_predictions=[
            SpeciesPrediction(
                species_code=code,
                common_name=common,
                scientific_name=sci,
                calibrated_prob=conf,
                raw_prob=conf,
            )
        ],
        quality=QualityReport(severity="OK", metrics={}),
        audio_segment_stats=seg_stats,
    )


def _make_open_set(modality: str, assessment: str, novelty: float) -> OpenSetDecision:
    return OpenSetDecision(
        modality=modality,  # type: ignore[arg-type]
        assessment=assessment,  # type: ignore[arg-type]
        novelty_score=novelty,
        confidence_uncertainty=0.531,
        entropy_component=0.42,
        prototype_distance_component=0.72,
        calibrated_confidence=0.469,
        margin_top1_vs_top2=0.12,
        prototype_cosine_distance=0.58,
        thresholds_used={"novelty_threshold": 0.65, "confidence_threshold": 0.6},
        reasons=["Novelty exceeded frozen threshold."],
    )


def test_assessment_aware_presentations_all_five_states() -> None:
    # 1. KNOWN
    known = present_investigation_outcome(
        {
            "assessment": "KNOWN",
            "candidate_species": "whtkin2",
            "common_name": "White-throated Kingfisher",
            "scientific_name": "Halcyon smyrnensis",
            "confidence": 0.942,
            "evidence_agreement": "SINGLE_MODALITY_IMAGE_ONLY",
            "recommended_next_action": "LOG_KNOWN_SPECIES_OBSERVATION",
        }
    )
    assert known["primary_heading"] == "White-throated Kingfisher"
    assert known["secondary_heading"] == "Halcyon smyrnensis"
    assert known["status_label"] == "Known Species"
    assert known["confidence_label"] == "Calibrated Identification Confidence"
    assert known["margin_applicable"] is True

    # 2. POTENTIALLY_UNFAMILIAR never presents known species as confirmed ID
    unfam = present_investigation_outcome(
        {
            "assessment": "POTENTIALLY_UNFAMILIAR",
            "candidate_species": "houcro1",
            "common_name": "House Crow",
            "scientific_name": "Corvus splendens",
            "confidence": 0.469,
            "evidence_agreement": "SINGLE_MODALITY_IMAGE_ONLY",
            "recommended_next_action": "CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION",
        }
    )
    assert unfam["primary_heading"] == "Potentially Unfamiliar Species"
    assert "House Crow" not in unfam["primary_heading"]
    assert unfam["closest_reference_text"] == "House Crow (Corvus splendens)"
    assert unfam["confidence_label"] == "Closest Reference Confidence"
    assert "Specialist verification is required" in unfam["caution_banner"]

    # 3. AMBIGUOUS multimodal disagreement -> Conflicting Wildlife Evidence + "Not applicable" margin
    disagree_payload = {
        "assessment": "AMBIGUOUS",
        "candidate_species": "asikoe2",
        "common_name": "Asian Koel",
        "scientific_name": "Eudynamys scolopaceus",
        "confidence": 0.788,
        "uncertainty_margin": 0.0,
        "evidence_agreement": "DISAGREE_MULTIMODAL",
        "image_evidence": {"status": "OK", "predicted_species": "bladro1", "common_name": "Black Drongo", "calibrated_confidence": 0.699},
        "audio_evidence": {"status": "OK", "predicted_species": "asikoe2", "common_name": "Asian Koel", "calibrated_confidence": 0.788},
        "recommended_next_action": "EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT",
    }
    amb = present_investigation_outcome(disagree_payload)
    assert amb["primary_heading"] == "Conflicting Wildlife Evidence"
    assert has_cross_modal_disagreement(disagree_payload) is True
    assert is_margin_applicable(disagree_payload) is False
    assert amb["margin_applicable"] is False
    assert amb["visual_candidate_text"] == "Black Drongo — 69.9%"
    assert amb["acoustic_candidate_text"] == "Asian Koel — 78.8%"

    # 4. NOISE audio-only vs image-only never puts rejected candidate in primary heading
    noise_aud = present_investigation_outcome(
        {
            "assessment": "NOISE",
            "candidate_species": "whtkin2",
            "common_name": "White-throated Kingfisher",
            "confidence": 0.41,
            "audio_evidence": {"status": "OK", "predicted_species": "whtkin2"},
            "recommended_next_action": "ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS",
        }
    )
    assert noise_aud["primary_heading"] == "Environmental Noise Detected"
    assert "White-throated Kingfisher" not in noise_aud["primary_heading"]
    assert "bird call" in noise_aud["secondary_heading"].lower()
    assert noise_aud["margin_applicable"] is False

    noise_img = present_investigation_outcome(
        {
            "assessment": "NOISE",
            "image_evidence": {"status": "OK", "predicted_species": "whtkin2"},
            "recommended_next_action": "ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS",
        }
    )
    assert "photograph" in noise_img["secondary_heading"].lower()

    # 5. INSUFFICIENT_EVIDENCE
    insuf = present_investigation_outcome(
        {
            "assessment": "INSUFFICIENT_EVIDENCE",
            "recommended_next_action": "INSPECT_SENSOR_HEALTH_AND_REACQUIRE_MEDIA",
        }
    )
    assert insuf["primary_heading"] == "Insufficient Evidence"
    assert insuf["margin_applicable"] is False


def test_novelty_greater_than_one_and_recommendations_and_alerts() -> None:
    os_dec = _make_open_set("image", "POTENTIALLY_UNFAMILIAR", novelty=1.099)
    assert os_dec.novelty_score == 1.099

    for enum_key in RECOMMENDATION_LABELS:
        prose = format_recommendation(enum_key)
        assert "_" not in prose
        assert len(prose) > 15

    fallback = format_recommendation("NEW_FUTURE_RECOMMENDATION_ENUM")
    assert fallback == "New future recommendation enum."

    assert (
        build_alert_title("CRITICAL", "POTENTIALLY_UNFAMILIAR", "House Crow", "houcro1")
        == "CRITICAL: Potentially Unfamiliar Species (closest known reference: House Crow)"
    )


def test_scientific_explainer_single_segment_and_absent_modality_guards() -> None:
    explainer = DeterministicEvidenceExplainer()

    # Audio-only with 1 usable segment: must NEVER mention visual checks evaluated, and must state 1-segment limitation
    aud_pred = _make_pred("audio", "asikoe2", "Asian Koel", "Eudynamys scolopaceus", 0.91, usable_segments=1)
    fusion = FusionDecision(
        assessment="KNOWN",
        candidate_species="asikoe2",
        common_name="Asian Koel",
        scientific_name="Eudynamys scolopaceus",
        confidence=0.91,
        uncertainty_entropy=0.28,
        uncertainty_margin=0.61,
        modalities_present=["audio"],
        evidence_agreement="SINGLE_MODALITY_AUDIO_ONLY",
        fusion_notes=["Single-modality audio evidence."],
    )
    eco = EcologicalSummary(
        species_code="asikoe2",
        reference_sample_size=240,
        geographic_support="SUPPORTED",
        seasonal_support="INSUFFICIENT_EVIDENCE",
        elevation_compatibility="NOT_PROVIDED",
        habitat_support="NOT_PROVIDED",
        interpretation="SUPPORTED",
    )
    text = explainer.explain(
        fusion=fusion,
        priority="LOW",
        recommended_action="LOG_KNOWN_SPECIES_OBSERVATION",
        image_pred=None,
        audio_pred=aud_pred,
        image_open_set=None,
        audio_open_set=_make_open_set("audio", "KNOWN", novelty=0.19),
        ecology=eco,
    )
    assert explainer.provider_name == "deterministic_evidence_engine_v2"
    assert "Visual Findings:" not in text
    assert "Acoustic and visual checks" not in text
    assert "One usable segment. Cross-segment consistency cannot be established." in text
    assert "Seasonal evidence unavailable." in text
    assert "Single-modality submission (no visual evidence supplied)." in text

    # Multi-segment consistency check (>= 2 segments)
    aud_multi = _make_pred("audio", "asikoe2", "Asian Koel", "Eudynamys scolopaceus", 0.91, usable_segments=3, consistency=0.67)
    text_multi = explainer.explain(
        fusion=fusion,
        priority="LOW",
        recommended_action="LOG_KNOWN_SPECIES_OBSERVATION",
        image_pred=None,
        audio_pred=aud_multi,
        image_open_set=None,
        audio_open_set=_make_open_set("audio", "KNOWN", novelty=0.19),
        ecology=None,
    )
    assert "3 usable segments with 67% cross-segment consistency." in text_multi


def test_ecological_summary_prose_disclaimers() -> None:
    eco = {
        "species_code": "houcro1",
        "reference_sample_size": 500,
        "geographic_support": "SUPPORTED",
        "seasonal_support": "INSUFFICIENT_EVIDENCE",
        "elevation_compatibility": "NOT_PROVIDED",
        "habitat_support": "NOT_PROVIDED",
        "interpretation": "SUPPORTED",
    }
    unfam_eco = format_ecological_summary_prose(eco, "POTENTIALLY_UNFAMILIAR", "House Crow")
    assert "closest known reference species" in unfam_eco["headline"].lower()
    assert "does not establish the identity" in unfam_eco["headline"].lower()
    assert "Seasonal evidence unavailable." in unfam_eco["detail"]
    assert "Elevation information not provided." in unfam_eco["detail"]
    assert "Habitat information not provided." in unfam_eco["detail"]

    noise_eco = format_ecological_summary_prose(eco, "NOISE", "White-throated Kingfisher")
    assert noise_eco["show_prominently"] is False

    known_eco = format_ecological_summary_prose(eco, "KNOWN", "House Crow")
    assert known_eco["headline"] == "Regional reference records support this species within the selected area."
