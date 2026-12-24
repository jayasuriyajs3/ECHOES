"""Automated tests for redesigned Phase 13E A4 Investigation PDF reports."""

from __future__ import annotations

import io
from pathlib import Path
import sys

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.reporting import generate_investigation_pdf


def _base_payload(obs_id: str, assessment: str, **overrides) -> dict:
    payload = {
        "observation_id": obs_id,
        "assessment": assessment,
        "candidate_species": "whtkin2",
        "common_name": "White-throated Kingfisher",
        "scientific_name": "Halcyon smyrnensis",
        "confidence": 0.942,
        "uncertainty_entropy": 0.312,
        "uncertainty_margin": 0.72,
        "evidence_agreement": "SINGLE_MODALITY_IMAGE_ONLY",
        "investigation_priority": "LOW",
        "recommended_next_action": "LOG_KNOWN_SPECIES_OBSERVATION",
        "explanation": (
            "Investigation Summary: Calibrated vision analysis identifies White-throated Kingfisher (Halcyon smyrnensis).\n"
            "Recommended Next Action: Record this observation in the wildlife monitoring registry."
        ),
        "explanation_source": "deterministic_evidence_engine_v2",
        "image_evidence": {
            "modality": "image",
            "status": "OK",
            "original_filename": "field_photo.jpg",
            "predicted_species": "whtkin2",
            "common_name": "White-throated Kingfisher",
            "scientific_name": "Halcyon smyrnensis",
            "calibrated_confidence": 0.942,
            "raw_confidence": 0.955,
            "top1_top2_margin": 0.72,
            "entropy": 0.312,
            "top3_predictions": [
                {"species_code": "whtkin2", "common_name": "White-throated Kingfisher", "calibrated_probability": 0.942},
                {"species_code": "bladro1", "common_name": "Black Drongo", "calibrated_probability": 0.031},
                {"species_code": "houcro1", "common_name": "House Crow", "calibrated_probability": 0.015},
            ],
            "quality": {"severity": "OK", "metrics": {"width": 1024, "height": 768, "mean_brightness": 124.0, "blur_laplacian_var": 320.0}},
        },
        "audio_evidence": None,
        "image_open_set": {
            "modality": "image",
            "state": "KNOWN",
            "cosine_distance": 0.215,
            "novelty_score": 0.184,
            "thresholds_applied": {"novelty_threshold": 0.65, "confidence_threshold": 0.60},
            "reasons": ["Matches prototype distribution within calibrated thresholds."],
        },
        "audio_open_set": None,
        "ecological_plausibility": {
            "species_code": "whtkin2",
            "reference_sample_size": 1420,
            "geographic_support": "SUPPORTED",
            "seasonal_support": "INSUFFICIENT_EVIDENCE",
            "elevation_compatibility": "NOT_PROVIDED",
            "habitat_support": "NOT_PROVIDED",
            "interpretation": "SUPPORTED",
            "reasons": [],
        },
        "warnings": [],
        "model_and_threshold_provenance": {
            "image_architecture": "EfficientNet-B0",
            "audio_architecture": "EfficientNet-B0 (Audio MIL)",
            "inference_runtime": "onnxruntime",
            "temperature_image": 1.482,
            "temperature_audio": 1.314,
            "threshold_version": "frozen-phase4-v1",
            "hf_model_revision": "onnx-v1",
        },
    }
    payload.update(overrides)
    return payload


def _extract_pdf_text(pdf_bytes: bytes) -> tuple[int, str]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    full_text = " ".join((" ".join((p.extract_text() or "").split())) for p in reader.pages)
    return len(reader.pages), full_text


def test_pdf_generation_across_all_assessments_and_edge_cases() -> None:
    cases = [
        ("KNOWN image only", _base_payload("obs_01", "KNOWN"), "White-throated Kingfisher"),
        (
            "KNOWN audio 1 seg",
            _base_payload(
                "obs_02",
                "KNOWN",
                image_evidence=None,
                image_open_set=None,
                evidence_agreement="SINGLE_MODALITY_AUDIO_ONLY",
                audio_evidence={
                    "modality": "audio",
                    "status": "OK",
                    "original_filename": "one_seg.ogg",
                    "predicted_species": "asikoe2",
                    "common_name": "Asian Koel",
                    "scientific_name": "Eudynamys scolopaceus",
                    "calibrated_confidence": 0.91,
                    "top3_predictions": [{"common_name": "Asian Koel", "calibrated_probability": 0.91}],
                    "quality": {"severity": "OK", "metrics": {"duration_sec": 3.0, "spectral_centroid_hz": 2150.0, "silence_ratio": 0.1}},
                    "audio_segment_stats": {"usable_non_silent_segments": 1, "segment_consistency_ratio": 1.0, "has_segment_disagreement": False},
                },
                audio_open_set={"modality": "audio", "state": "KNOWN", "cosine_distance": 0.24, "novelty_score": 0.21, "thresholds_applied": {"novelty_threshold": 0.65}},
            ),
            "One usable segment. Cross-segment consistency cannot be established.",
        ),
        (
            "AMBIGUOUS disagreement",
            _base_payload(
                "obs_03",
                "AMBIGUOUS",
                candidate_species="asikoe2",
                common_name="Asian Koel",
                scientific_name="Eudynamys scolopaceus",
                confidence=0.788,
                uncertainty_margin=0.0,
                evidence_agreement="DISAGREE_MULTIMODAL",
                investigation_priority="HIGH",
                recommended_next_action="EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT",
                audio_evidence={
                    "modality": "audio",
                    "status": "OK",
                    "original_filename": "koel.ogg",
                    "predicted_species": "asikoe2",
                    "common_name": "Asian Koel",
                    "calibrated_confidence": 0.788,
                    "top3_predictions": [{"common_name": "Asian Koel", "calibrated_probability": 0.788}],
                    "quality": {"severity": "OK", "metrics": {}},
                },
            ),
            "Conflicting Wildlife Evidence",
        ),
        (
            "POTENTIALLY_UNFAMILIAR novelty > 1",
            _base_payload(
                "obs_04",
                "POTENTIALLY_UNFAMILIAR",
                candidate_species="houcro1",
                common_name="House Crow",
                scientific_name="Corvus splendens",
                confidence=0.469,
                investigation_priority="CRITICAL",
                recommended_next_action="CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION",
                image_open_set={
                    "modality": "image",
                    "state": "POTENTIALLY_UNFAMILIAR",
                    "cosine_distance": 0.74,
                    "novelty_score": 1.099,
                    "thresholds_applied": {"novelty_threshold": 0.65},
                },
            ),
            "Potentially Unfamiliar Species",
        ),
        (
            "NOISE audio only",
            _base_payload(
                "obs_05",
                "NOISE",
                image_evidence=None,
                image_open_set=None,
                audio_evidence={"modality": "audio", "status": "OK", "predicted_species": "whtkin2", "common_name": "White-throated Kingfisher", "calibrated_confidence": 0.41, "top3_predictions": [{"common_name": "White-throated Kingfisher", "calibrated_probability": 0.41}], "quality": {"severity": "POOR", "metrics": {}}},
                evidence_agreement="SINGLE_MODALITY_AUDIO_ONLY",
                recommended_next_action="ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS",
            ),
            "Environmental Noise Detected",
        ),
        (
            "INSUFFICIENT_EVIDENCE",
            _base_payload(
                "obs_06",
                "INSUFFICIENT_EVIDENCE",
                ecological_plausibility=None,
                recommended_next_action="INSPECT_SENSOR_HEALTH_AND_REACQUIRE_MEDIA",
            ),
            "Insufficient Evidence",
        ),
        (
            "Long scientific name and long recommendation",
            _base_payload(
                "obs_07",
                "POTENTIALLY_UNFAMILIAR",
                scientific_name="Chrysocolaptes_socialis_subspecies_nilgiriensis_extended_taxon_verification_label",
                recommended_next_action="EXTENDED_FIELD_VERIFICATION_PROTOCOL_REQUIRING_COORDINATED_ACOUSTIC_AND_VISUAL_SURVEYS",
            ),
            "Page 1 of",
        ),
    ]

    for label, payload, required_snippet in cases:
        pdf_bytes = generate_investigation_pdf(
            payload,
            location_name="Upper Bhavani Cloud Forest Transect — High-Elevation Shola Boundary",
            observation_timestamp="2026-12-20T06:15:00Z",
            user_notes="Automated Phase 13E regression check.",
            created_at_iso="2026-12-20T06:16:00Z",
        )
        assert pdf_bytes.startswith(b"%PDF-"), f"Invalid PDF header for {label}"
        pages, text = _extract_pdf_text(pdf_bytes)
        assert pages >= 1
        assert required_snippet in text, f"Missing '{required_snippet}' in {label}"
        assert "SCIENTIFIC INTEGRITY NOTICE" in text
        assert f"Page 1 of {pages}" in text
        # Raw recommendation enum must never appear verbatim in Section 8
        assert "CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION" not in text
