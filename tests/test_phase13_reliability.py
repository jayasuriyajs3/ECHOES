"""Phase 13 automated regression tests: audio noise rules, multimodal fusion, explanations & ONNX parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.fusion.multimodal import fuse_predictions
from echoes.investigation.engine import DeterministicEvidenceExplainer, build_investigation_result
from echoes.investigation.onnx_service import EchoesOnnxPipelineService
from echoes.investigation.schemas import (
    AudioSegmentStats,
    EcologicalSummary,
    ModalityPrediction,
    OpenSetDecision,
    QualityReport,
    SpeciesPrediction,
)
from echoes.investigation.service import EchoesPipelineService
from echoes.open_set.detector import detect_unfamiliar


def _pred(
    modality: str,
    species: str = "asikoe2",
    common_name: str = "Asian Koel",
    conf: float = 0.80,
    margin: float = 0.65,
    cos_dist: float = 0.14,
    severity: str = "OK",
    seg_usable: int = 3,
    seg_disagree: float = 0.0,
    cent_hz: float = 2200.0,
    flat: float = 0.01,
    sil_pct: float = 0.0,
    rms: float = 0.04,
) -> ModalityPrediction:
    second_sp = "bladro1" if species != "bladro1" else "asikoe2"
    top3 = [
        SpeciesPrediction(
            species_code=species,
            common_name=common_name,
            scientific_name="Sci A",
            calibrated_prob=conf,
            raw_prob=conf,
        ),
        SpeciesPrediction(
            species_code=second_sp,
            common_name="Other Species",
            scientific_name="Sci B",
            calibrated_prob=max(0.0, conf - margin),
            raw_prob=max(0.0, conf - margin),
        ),
    ]
    seg_stats = (
        AudioSegmentStats(
            total_segments=seg_usable,
            usable_non_silent_segments=seg_usable,
            silent_segments=0,
            segment_agreement_ratio=max(0.0, 1.0 - seg_disagree),
            segment_disagreement_score=seg_disagree,
            segment_unique_top1_classes=1 if seg_disagree == 0.0 else 2,
            has_segment_disagreement=seg_disagree > 0.0,
        )
        if modality == "audio"
        else None
    )
    metrics = (
        {
            "rms_energy": rms,
            "silence_pct": sil_pct,
            "spectral_flatness_mean": flat,
            "spectral_centroid_hz": cent_hz,
            "duration_sec": 10.0,
        }
        if modality == "audio"
        else {"brightness_mean": 120.0, "contrast_std": 45.0, "blur_laplacian_var": 350.0}
    )
    return ModalityPrediction(
        modality=modality,  # type: ignore[arg-type]
        status="OK",
        predicted_species=species,
        common_name=common_name,
        scientific_name="Sci A",
        top3_predictions=top3,
        calibrated_confidence=conf,
        raw_confidence=conf,
        margin_top1_vs_top2=margin,
        entropy=0.25 if conf >= 0.7 else 1.5,
        normalized_entropy=0.11 if conf >= 0.7 else 0.65,
        prototype_cosine_distance=cos_dist,
        nearest_prototype_species=species,
        audio_segment_stats=seg_stats,
        quality=QualityReport(decoding_status="OK", severity=severity, metrics=metrics),  # type: ignore[arg-type]
    )


def _os_dec(modality: str, assessment: str, reasons: list[str] | None = None) -> OpenSetDecision:
    return OpenSetDecision(
        modality=modality,  # type: ignore[arg-type]
        assessment=assessment,  # type: ignore[arg-type]
        novelty_score=0.25 if assessment == "KNOWN" else 0.65,
        confidence_uncertainty=0.2,
        entropy_component=0.15,
        prototype_distance_component=0.3,
        calibrated_confidence=0.85 if assessment == "KNOWN" else 0.45,
        margin_top1_vs_top2=0.70 if assessment == "KNOWN" else 0.15,
        prototype_cosine_distance=0.15 if assessment == "KNOWN" else 0.30,
        reasons=reasons or [],
    )


def _v2_cfg() -> dict:
    return json.loads((PROJECT_ROOT / "configs" / "open_set_thresholds_v2.json").read_text(encoding="utf-8"))


def test_v2_protects_low_frequency_tonal_birds_but_rejects_real_and_high_conf_noise() -> None:
    cfg = _v2_cfg()

    # Low spectral centroid tonal bird call (like low koel vocalizations) must NOT be NOISE
    tonal_bird = _pred("audio", species="asikoe2", conf=0.788, margin=0.73, cos_dist=0.1874, cent_hz=604.8, flat=0.0085, seg_usable=3, seg_disagree=0.0)
    dec_bird = detect_unfamiliar(tonal_bird, cfg)
    assert dec_bird.assessment in {"KNOWN", "AMBIGUOUS"}
    assert dec_bird.assessment != "NOISE"

    # Real broadband noise must still be NOISE
    broadband_noise = _pred("audio", conf=0.38, margin=0.12, cos_dist=0.28, cent_hz=2100.0, flat=0.11, seg_usable=1)
    assert detect_unfamiliar(broadband_noise, cfg).assessment == "NOISE"

    # High-softmax mechanical noise with extreme prototype cosine distance must NOT be trusted blindly
    mechanical_noise = _pred("audio", conf=0.86, margin=0.75, cos_dist=0.45, cent_hz=250.0, flat=0.001, seg_usable=1)
    assert detect_unfamiliar(mechanical_noise, cfg).assessment == "NOISE"


def test_multimodal_fusion_covers_disagreement_quality_asymmetry_and_ecology_bounds() -> None:
    cfg = _v2_cfg()
    eco_supported = EcologicalSummary(species_code="asikoe2", interpretation="SUPPORTED", reference_sample_size=500)

    # 1. Two reliable modalities disagree -> AMBIGUOUS (discounted confidence, never blind KNOWN)
    p_img = _pred("image", species="bladro1", common_name="Black Drongo", conf=0.70, margin=0.50, cos_dist=0.28)
    p_aud = _pred("audio", species="asikoe2", common_name="Asian Koel", conf=0.79, margin=0.73, cos_dist=0.187)
    d_img = detect_unfamiliar(p_img, cfg)
    d_aud = detect_unfamiliar(p_aud, cfg)
    f_dis = fuse_predictions(p_img, d_img, p_aud, d_aud, eco_supported)
    assert f_dis.assessment == "AMBIGUOUS"
    assert f_dis.evidence_agreement in {"DISAGREE_MULTIMODAL", "DISAGREE_QUALITY_WEIGHTED"}
    assert f_dis.confidence < max(float(p_img.calibrated_confidence), float(p_aud.calibrated_confidence))

    # 2. Strong audio + weak poor image -> quality-weighted toward audio while remaining AMBIGUOUS
    p_img_weak = _pred("image", species="houcro1", common_name="House Crow", conf=0.55, margin=0.20, cos_dist=0.35, severity="POOR")
    p_aud_strong = _pred("audio", species="asikoe2", common_name="Asian Koel", conf=0.86, margin=0.75, cos_dist=0.12, severity="OK")
    f_aw = fuse_predictions(
        p_img_weak,
        _os_dec("image", "AMBIGUOUS"),
        p_aud_strong,
        _os_dec("audio", "KNOWN"),
        eco_supported,
    )
    assert f_aw.assessment == "AMBIGUOUS"
    assert f_aw.evidence_agreement == "DISAGREE_QUALITY_WEIGHTED"
    assert f_aw.candidate_species == "asikoe2"

    # 3. Ecology SUPPORTED alone NEVER upgrades AMBIGUOUS -> KNOWN
    p_img_amb = _pred("image", species="asikoe2", conf=0.50, margin=0.10, cos_dist=0.25)
    d_img_amb = detect_unfamiliar(p_img_amb, cfg)
    assert d_img_amb.assessment == "AMBIGUOUS"
    f_eco = fuse_predictions(p_img_amb, d_img_amb, None, None, eco_supported)
    assert f_eco.assessment == "AMBIGUOUS"

    # 4. Borderline audio flagged NOISE yet coherent call disagreeing with image -> AMBIGUOUS safety fallback
    d_aud_forced_noise = _os_dec("audio", "NOISE", reasons=["Simulated borderline trigger"])
    f_bn = fuse_predictions(p_img, d_img, p_aud, d_aud_forced_noise, None)
    assert f_bn.assessment == "AMBIGUOUS"
    assert f_bn.evidence_agreement == "CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE"


def test_officer_friendly_explanations_avoid_internal_enum_jargon() -> None:
    p_img = _pred("image", species="bladro1", common_name="Black Drongo", conf=0.70, margin=0.50, cos_dist=0.28)
    p_aud = _pred("audio", species="asikoe2", common_name="Asian Koel", conf=0.79, margin=0.73, cos_dist=0.187)
    d_img = _os_dec("image", "KNOWN")
    d_aud = _os_dec("audio", "AMBIGUOUS")
    eco = EcologicalSummary(species_code="asikoe2", interpretation="INSUFFICIENT_EVIDENCE", reference_sample_size=0)
    fusion = fuse_predictions(p_img, d_img, p_aud, d_aud, eco)
    res = build_investigation_result(
        observation_id="test_officer_prose",
        fusion=fusion,
        image_pred=p_img,
        audio_pred=p_aud,
        image_open_set=d_img,
        audio_open_set=d_aud,
        ecology=eco,
        provenance={"thresholds_version": "2.0.0-phase13"},
        explainer=DeterministicEvidenceExplainer(),
    )
    assert res.explanation_source == "deterministic_evidence_engine_v2"
    for raw_enum in (
        "DISAGREE_MULTIMODAL",
        "SINGLE_MODALITY_IMAGE_ONLY",
        "IMAGE_VALID_AUDIO_NON_BIOLOGICAL",
        "LOG_KNOWN_SPECIES_OBSERVATION",
        "EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT",
    ):
        assert raw_enum not in res.explanation


def test_onnx_manifest_v1_hash_untouched_and_real_pair_resolved_via_v2() -> None:
    manifest = json.loads((PROJECT_ROOT / "models" / "artifact_manifest_onnx.json").read_text(encoding="utf-8"))
    v1_entry = [a for a in manifest["artifacts"] if a["path"] == "configs/open_set_thresholds.json"][0]
    actual_sha = hashlib.sha256((PROJECT_ROOT / "configs" / "open_set_thresholds.json").read_bytes()).hexdigest()
    assert actual_sha == v1_entry["sha256"]

    pt_svc = EchoesPipelineService(PROJECT_ROOT, device="cpu")
    ox_svc = EchoesOnnxPipelineService(PROJECT_ROOT)
    v2_cfg = _v2_cfg()

    img_p = PROJECT_ROOT / "datasets/raw/images/known/asikoe2/inat_157429304_272201776.jpeg"
    aud_p = PROJECT_ROOT / "datasets/raw/audio/known/asikoe2/XC163887.ogg"
    ox_img = ox_svc.predict_image(img_p)
    ox_aud = ox_svc.predict_audio(aud_p)
    pt_aud = pt_svc.predict_audio(aud_p)

    assert abs(float(ox_aud.calibrated_confidence) - float(pt_aud.calibrated_confidence)) < 1e-4
    d_img = detect_unfamiliar(ox_img, v2_cfg)
    d_aud = detect_unfamiliar(ox_aud, v2_cfg)
    assert d_aud.assessment != "NOISE"
    fused = fuse_predictions(ox_img, d_img, ox_aud, d_aud, None)
    assert fused.assessment == "AMBIGUOUS"
