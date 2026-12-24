"""Automated test suite for Phase 5 Open-Set & Phase 6 Multimodal Fusion / Investigation / Clustering."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.clustering.unfamiliar import cluster_unfamiliar_observations
from echoes.fusion.multimodal import fuse_predictions
from echoes.investigation.engine import determine_priority_and_action
from echoes.investigation.schemas import (
    AudioSegmentStats,
    EcologicalSummary,
    InvestigationResult,
    ModalityPrediction,
    OpenSetDecision,
    QualityReport,
    SpeciesPrediction,
    UnfamiliarObservationItem,
)
from echoes.investigation.service import (
    assess_ecology,
    detect_unfamiliar,
    get_echoes_service,
    investigate_observation,
    predict_audio,
    predict_image,
)
from echoes.open_set.detector import compute_species_prototypes, score_embedding_against_prototypes


def _make_pred(
    modality: str,
    species: str = "asikoe2",
    conf: float = 0.88,
    margin: float = 0.72,
    cos_dist: float = 0.12,
    severity: str = "OK",
    flags: list[str] | None = None,
    qa_metrics: dict | None = None,
    seg_disagree: float = 0.0,
) -> ModalityPrediction:
    top3 = [
        SpeciesPrediction(
            species_code=species,
            common_name=species,
            scientific_name="Sci Name",
            calibrated_prob=conf,
            raw_prob=conf,
        ),
        SpeciesPrediction(
            species_code="bladro1" if species != "bladro1" else "asikoe2",
            common_name="RunnerUp",
            scientific_name="Sci 2",
            calibrated_prob=max(0.0, conf - margin),
            raw_prob=max(0.0, conf - margin),
        ),
    ]
    seg_stats = (
        AudioSegmentStats(
            total_segments=4,
            usable_non_silent_segments=4,
            silent_segments=0,
            segment_agreement_ratio=1.0 - seg_disagree,
            segment_disagreement_score=seg_disagree,
        )
        if modality == "audio"
        else None
    )
    return ModalityPrediction(
        modality=modality,  # type: ignore[arg-type]
        status="OK",
        predicted_species=species,
        common_name=species,
        scientific_name="Sci Name",
        top3_predictions=top3,
        calibrated_confidence=conf,
        raw_confidence=conf,
        margin_top1_vs_top2=margin,
        entropy=0.3 if conf > 0.7 else 1.8,
        normalized_entropy=0.13 if conf > 0.7 else 0.78,
        prototype_cosine_distance=cos_dist,
        nearest_prototype_species=species,
        audio_segment_stats=seg_stats,
        quality=QualityReport(
            decoding_status="OK",
            severity=severity,  # type: ignore[arg-type]
            flags=flags or [],
            metrics=qa_metrics or (
                {"rms_energy": 0.05, "silence_pct": 1.0, "spectral_flatness_mean": 0.01, "spectral_centroid_hz": 2500.0, "duration_sec": 10.0}
                if modality == "audio"
                else {"brightness_mean": 120.0, "contrast_std": 45.0, "blur_laplacian_var": 400.0}
            ),
        ),
    )


def _make_os_dec(modality: str, assessment: str, novelty: float = 0.25) -> OpenSetDecision:
    return OpenSetDecision(
        modality=modality,  # type: ignore[arg-type]
        assessment=assessment,  # type: ignore[arg-type]
        novelty_score=novelty,
        confidence_uncertainty=0.2,
        entropy_component=0.15,
        prototype_distance_component=0.3,
        calibrated_confidence=0.85 if assessment == "KNOWN" else 0.35,
        margin_top1_vs_top2=0.70 if assessment == "KNOWN" else 0.10,
        prototype_cosine_distance=0.15 if assessment == "KNOWN" else 0.45,
    )


def test_open_set_thresholds_and_prototypes_calibrated_properly() -> None:
    cfg = json.loads((PROJECT_ROOT / "configs" / "open_set_thresholds.json").read_text(encoding="utf-8"))
    assert set(cfg["classes"]) == {
        "asikoe2", "bladro1", "blhori1", "comior1", "gybpri1",
        "houcro1", "putbab1", "ruftre2", "tibfly3", "whtkin2",
    }
    for mod in ("image", "audio"):
        p_file = PROJECT_ROOT / cfg["modalities"][mod]["prototype_file"]
        assert p_file.is_file()
        npz = np.load(p_file)
        assert npz["prototypes"].shape == (10, 1280)
        assert 0.0 < cfg["modalities"][mod]["unfam_novelty_min"] < 1.0


def test_open_set_detector_covers_all_five_categories() -> None:
    svc = get_echoes_service(PROJECT_ROOT, device="cpu")

    # 1. KNOWN image
    p_known = _make_pred("image", species="asikoe2", conf=0.92, margin=0.85, cos_dist=0.22)
    assert svc.detect_unfamiliar(p_known).assessment == "KNOWN"

    # 2. AMBIGUOUS image (low confidence & close to prototype)
    p_amb = _make_pred("image", species="asikoe2", conf=0.45, margin=0.08, cos_dist=0.28)
    assert svc.detect_unfamiliar(p_amb).assessment == "AMBIGUOUS"

    # 3. POTENTIALLY_UNFAMILIAR image (far distance + high novelty)
    p_unfam = _make_pred("image", species="asikoe2", conf=0.35, margin=0.05, cos_dist=0.58)
    assert svc.detect_unfamiliar(p_unfam).assessment == "POTENTIALLY_UNFAMILIAR"

    # 4. NOISE audio (broadband low centroid + distant embedding)
    p_noise = _make_pred(
        "audio",
        conf=0.35,
        margin=0.10,
        cos_dist=0.30,
        qa_metrics={"rms_energy": 0.05, "silence_pct": 2.0, "spectral_flatness_mean": 0.12, "spectral_centroid_hz": 700.0, "duration_sec": 5.0},
    )
    assert svc.detect_unfamiliar(p_noise).assessment == "NOISE"

    # 5. INSUFFICIENT_EVIDENCE (decode error)
    p_err = ModalityPrediction(
        modality="image",
        status="ERROR",
        quality=QualityReport(decoding_status="DECODE_ERROR", severity="CORRUPTED"),
        error_message="corrupt",
    )
    assert svc.detect_unfamiliar(p_err).assessment == "INSUFFICIENT_EVIDENCE"


def test_multimodal_fusion_handles_all_cases_without_blind_averaging() -> None:
    eco_supported = EcologicalSummary(species_code="asikoe2", interpretation="SUPPORTED", reference_sample_size=1200)
    eco_insuff = EcologicalSummary(species_code="asikoe2", interpretation="INSUFFICIENT_EVIDENCE", reference_sample_size=1200)
    eco_unusual = EcologicalSummary(species_code="asikoe2", interpretation="UNUSUAL", reference_sample_size=1200)

    p_img = _make_pred("image", species="asikoe2", conf=0.90)
    p_aud = _make_pred("audio", species="asikoe2", conf=0.88)
    d_img_k = _make_os_dec("image", "KNOWN")
    d_aud_k = _make_os_dec("audio", "KNOWN")

    # 1. Both agree KNOWN
    f1 = fuse_predictions(p_img, d_img_k, p_aud, d_aud_k, eco_supported)
    assert f1.assessment == "KNOWN"
    assert f1.evidence_agreement == "AGREE_KNOWN"
    assert f1.confidence > 0.89  # corroboration, not naive 0.89 mean below max

    # 2. Both disagree on species
    p_aud_diff = _make_pred("audio", species="bladro1", conf=0.89)
    f2 = fuse_predictions(p_img, d_img_k, p_aud_diff, d_aud_k, eco_supported)
    assert f2.assessment == "AMBIGUOUS"
    assert f2.evidence_agreement == "DISAGREE_MULTIMODAL"

    # 3. Poor image quality disagrees with clean audio -> quality weighted
    p_img_poor = _make_pred("image", species="houcro1", conf=0.70, severity="POOR", flags=["EXTREME_BLUR_LT_30"])
    f3 = fuse_predictions(p_img_poor, _make_os_dec("image", "AMBIGUOUS"), p_aud, d_aud_k, eco_supported)
    assert f3.assessment == "AMBIGUOUS"
    assert f3.evidence_agreement == "DISAGREE_QUALITY_WEIGHTED"
    assert f3.candidate_species == "asikoe2"

    # 4. Missing audio (image-only) + insufficient ecology preserved cleanly
    f4 = fuse_predictions(p_img, d_img_k, None, None, eco_insuff)
    assert f4.assessment == "KNOWN"
    assert f4.modalities_missing == ["audio"]

    # 5. Ecological anomaly inside surveyed area downgrades KNOWN -> AMBIGUOUS HIGH priority
    f5 = fuse_predictions(p_img, d_img_k, p_aud, d_aud_k, eco_unusual)
    assert f5.assessment == "AMBIGUOUS"
    pri, _ = determine_priority_and_action(f5, p_img, p_aud, d_img_k, d_aud_k, eco_unusual)
    assert pri == "HIGH"

    # 6. Dual unfamiliar -> POTENTIALLY_UNFAMILIAR CRITICAL priority (never claims new species)
    f6 = fuse_predictions(
        p_img, _make_os_dec("image", "POTENTIALLY_UNFAMILIAR", novelty=0.82),
        p_aud, _make_os_dec("audio", "POTENTIALLY_UNFAMILIAR", novelty=0.80),
        None,
    )
    assert f6.assessment == "POTENTIALLY_UNFAMILIAR"
    pri6, _ = determine_priority_and_action(
        f6, p_img, p_aud,
        _make_os_dec("image", "POTENTIALLY_UNFAMILIAR", novelty=0.82),
        _make_os_dec("audio", "POTENTIALLY_UNFAMILIAR", novelty=0.80),
        None,
    )
    assert pri6 == "CRITICAL"


def test_unfamiliar_clustering_separates_modalities_and_finds_recurring_groups() -> None:
    rng = np.random.default_rng(42)
    base_img_a = rng.normal(size=1280); base_img_a /= np.linalg.norm(base_img_a)
    base_img_b = -base_img_a
    base_aud = rng.normal(size=1280); base_aud /= np.linalg.norm(base_aud)

    items = [
        UnfamiliarObservationItem(observation_id="img_1", modality="image", embedding=(base_img_a + 0.005 * rng.normal(size=1280)).tolist(), timestamp="2024-01-01"),
        UnfamiliarObservationItem(observation_id="img_2", modality="image", embedding=(base_img_a + 0.005 * rng.normal(size=1280)).tolist(), timestamp="2024-01-02"),
        UnfamiliarObservationItem(observation_id="img_3", modality="image", embedding=base_img_b.tolist(), timestamp="2024-01-03"),
        UnfamiliarObservationItem(observation_id="aud_1", modality="audio", embedding=(base_aud + 0.005 * rng.normal(size=1280)).tolist(), timestamp="2024-02-01"),
        UnfamiliarObservationItem(observation_id="aud_2", modality="audio", embedding=(base_aud + 0.005 * rng.normal(size=1280)).tolist(), timestamp="2024-02-02"),
    ]
    clusters = cluster_unfamiliar_observations(items)
    img_clusters = [c for c in clusters if c.modality == "image"]
    aud_clusters = [c for c in clusters if c.modality == "audio"]
    assert len(img_clusters) == 2
    assert img_clusters[0].num_related_observations == 2
    assert img_clusters[0].is_recurring_group is True
    assert len(aud_clusters) == 1
    assert aud_clusters[0].num_related_observations == 2


def test_real_end_to_end_cpu_inference_and_ecology_blocking() -> None:
    img_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_test.csv", nrows=1)
    aud_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "audio_test.csv", nrows=1)
    img_p = PROJECT_ROOT / str(img_test.iloc[0]["local_path"])
    aud_p = PROJECT_ROOT / str(aud_test.iloc[0]["local_path"])

    # CPU-only path verification (cloud readiness)
    p_i = predict_image(img_p, project_root=PROJECT_ROOT, device="cpu")
    p_a = predict_audio(aud_p, project_root=PROJECT_ROOT, device="cpu")
    assert p_i.status == "OK" and len(p_i.top3_predictions) == 3 and p_i.embedding_dim == 1280
    assert p_a.status == "OK" and len(p_a.top3_predictions) == 3 and p_a.embedding_dim == 1280
    assert detect_unfamiliar(p_i, project_root=PROJECT_ROOT, device="cpu").assessment in {
        "KNOWN", "AMBIGUOUS", "POTENTIALLY_UNFAMILIAR", "NOISE", "INSUFFICIENT_EVIDENCE"
    }

    # Unfamiliar ecological profile remains blocked operationally
    eco_unfam = assess_ecology("ashpri1", latitude=11.4, longitude=76.7, month=3, project_root=PROJECT_ROOT, device="cpu")
    assert eco_unfam.geographic_support == "WITHHELD_HELD_OUT_SPECIES"

    res = investigate_observation(
        image_path=img_p,
        audio_path=aud_p,
        latitude=11.41,
        longitude=76.70,
        month=4,
        project_root=PROJECT_ROOT,
        device="cpu",
    )
    assert isinstance(res, InvestigationResult)
    parsed = json.loads(res.model_dump_json())
    assert parsed["assessment"] in {"KNOWN", "AMBIGUOUS", "POTENTIALLY_UNFAMILIAR", "NOISE", "INSUFFICIENT_EVIDENCE"}
    assert parsed["investigation_priority"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert parsed["model_and_threshold_provenance"]["adaption_ai_connected"] is False


def test_standalone_cli_investigate_runs_cleanly() -> None:
    img_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_test.csv", nrows=1)
    img_p = PROJECT_ROOT / str(img_test.iloc[0]["local_path"])
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "investigate.py"),
            "--image",
            str(img_p),
            "--lat",
            "11.41",
            "--lon",
            "76.70",
            "--month",
            "4",
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["image_evidence"]["status"] == "OK"
    assert out["ecological_plausibility"]["species_code"] is not None
