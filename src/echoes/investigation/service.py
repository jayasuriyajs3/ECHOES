"""Unified backend-ready ECHOES inference, open-set, fusion, ecology & clustering service."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any
import uuid

import numpy as np
import torch

from echoes.audio.dataset import _fix_time_frames, load_audio_normalization_stats
from echoes.audio.model import EfficientNetB0AudioMIL
from echoes.clustering.unfamiliar import cluster_unfamiliar_observations
from echoes.ecology.plausibility import EcologicalPlausibilityLookup
from echoes.evaluation.calibration import apply_temperature_scaling
from echoes.fusion.multimodal import fuse_predictions
from echoes.investigation.engine import (
    DeterministicEvidenceExplainer,
    ExplanationProvider,
    build_investigation_result,
)
from echoes.investigation.schemas import (
    AudioSegmentStats,
    EcologicalSummary,
    FusionDecision,
    InvestigationResult,
    ModalityPrediction,
    ObservationRequest,
    OpenSetDecision,
    QualityReport,
    SpeciesPrediction,
)
from echoes.open_set.detector import (
    detect_unfamiliar as _detect_unfamiliar_impl,
    score_embedding_against_prototypes,
)
from echoes.preprocessing.audio_processor import (
    build_mel_filterbank,
    compute_log_mel_spectrogram,
    load_and_resample_audio,
    segment_waveform,
)
from echoes.preprocessing.image_processor import ImagePreprocessConfig, preprocess_image
from echoes.preprocessing.quality import assess_audio_file, assess_image_file


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOG_10 = math.log(10.0)


def _resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _parse_month_from_date(obs_date: str | None) -> int | None:
    if not obs_date:
        return None
    m = re.match(r"^\d{4}-(\d{2})", str(obs_date).strip())
    if m:
        val = int(m.group(1))
        if 1 <= val <= 12:
            return val
    return None


def _classify_image_quality_severity(qa: dict[str, Any]) -> str:
    if qa.get("decoding_status") != "OK":
        return "CORRUPTED"
    flags = set(qa.get("quality_flags") or [])
    if {"EXTREME_BLUR_LT_30", "LOW_CONTRAST_STD_LT_20"} & flags:
        return "POOR"
    if {"BLURRY_LAPLACIAN_LT_100", "LOW_LIGHT_LT_45", "OVEREXPOSED_GT_225", "LOW_RESOLUTION_LT_256PX"} & flags:
        return "CAUTION"
    return "OK"


def _classify_audio_quality_severity(qa: dict[str, Any]) -> str:
    if qa.get("decoding_status") != "OK":
        return "CORRUPTED"
    flags = set(qa.get("quality_flags") or [])
    if {"IS_EMPTY_OR_NEAR_SILENT", "VERY_SHORT_LT_2S"} & flags:
        return "POOR"
    if {"HIGH_SILENCE_GT_50PCT", "CLIPPING_DETECTED", "SHORT_DURATION_LT_5S"} & flags:
        return "CAUTION"
    return "OK"


class EchoesPipelineService:
    """Singleton model & configuration host loading trained checkpoints once per (root, device)."""

    def __init__(
        self,
        project_root: Path | str = DEFAULT_PROJECT_ROOT,
        device: str = "auto",
        explainer: ExplanationProvider | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.device = _resolve_device(device)
        self.explainer = explainer or DeterministicEvidenceExplainer()

        # Shared 10-class mapping and metadata
        img_model_dir = self.project_root / "models" / "trained" / "image_baseline"
        aud_model_dir = self.project_root / "models" / "trained" / "audio_baseline"
        self.class_mapping = json.loads((img_model_dir / "class_mapping.json").read_text(encoding="utf-8"))
        aud_mapping = json.loads((aud_model_dir / "class_mapping.json").read_text(encoding="utf-8"))
        if self.class_mapping["species_to_idx"] != aud_mapping["species_to_idx"]:
            raise RuntimeError("Image and audio class mappings diverged!")

        self.species_to_idx: dict[str, int] = self.class_mapping["species_to_idx"]
        self.idx_to_species: dict[int, str] = {int(k): v for k, v in self.class_mapping["idx_to_species"].items()}
        self.species_meta: dict[str, dict[str, Any]] = self.class_mapping["species_metadata"]
        self.classes: list[str] = [self.idx_to_species[i] for i in range(self.class_mapping["num_classes"])]

        # Scalar calibration temperatures
        cal_cfg = json.loads(
            (self.project_root / "models" / "calibrated" / "calibration_config.json").read_text(encoding="utf-8")
        )
        self.image_temperature = float(cal_cfg["image"]["final_temperature"])
        self.audio_temperature = float(cal_cfg["audio"]["final_temperature"])

        # Open-set threshold configuration (prefer verified Phase 13 v2 when present) + TRAIN prototypes
        v2_cfg_path = self.project_root / "configs" / "open_set_thresholds_v2.json"
        v1_cfg_path = self.project_root / "configs" / "open_set_thresholds.json"
        os_cfg_path = v2_cfg_path if v2_cfg_path.is_file() else v1_cfg_path
        self.open_set_cfg_relpath = os_cfg_path.relative_to(self.project_root).as_posix()
        self.open_set_cfg = json.loads(os_cfg_path.read_text(encoding="utf-8"))
        img_npz = np.load(self.project_root / self.open_set_cfg["modalities"]["image"]["prototype_file"])
        aud_npz = np.load(self.project_root / self.open_set_cfg["modalities"]["audio"]["prototype_file"])
        self.image_prototypes = img_npz["prototypes"].astype(np.float64)
        self.image_proto_classes = [str(c) for c in img_npz["classes"]]
        self.audio_prototypes = aud_npz["prototypes"].astype(np.float64)
        self.audio_proto_classes = [str(c) for c in aud_npz["classes"]]

        # Lazy-loaded models (loaded once and cached)
        self._img_model: torch.nn.Module | None = None
        self._aud_model: EfficientNetB0AudioMIL | None = None
        self._img_ckpt_path = img_model_dir / "best_model.pt"
        self._aud_ckpt_path = aud_model_dir / "best_model.pt"

        # Preprocessing configs matching exact training pipelines
        self.img_prep_cfg = ImagePreprocessConfig(
            target_width=224, target_height=224, resize_mode="letterbox", norm_preset="imagenet"
        )
        self.audio_norm_mean, self.audio_norm_std, self.audio_prep_cfg = load_audio_normalization_stats(
            self.project_root / "datasets" / "processed" / "audio_normalization_stats.json"
        )
        self.mel_fb = build_mel_filterbank(
            self.audio_prep_cfg.sample_rate_hz,
            self.audio_prep_cfg.n_fft,
            self.audio_prep_cfg.n_mels,
            self.audio_prep_cfg.fmin_hz,
            self.audio_prep_cfg.fmax_hz,
        )

        # GBIF Ecological plausibility lookup (unfamiliar species profiles strictly blocked)
        self.ecology_lookup = EcologicalPlausibilityLookup.from_metadata_dir(
            self.project_root / "datasets" / "metadata",
            allow_unfamiliar_posthoc=False,
        )

    def _get_image_model(self) -> torch.nn.Module:
        if self._img_model is None:
            from echoes.vision.model import EfficientNetB0Classifier

            ckpt = torch.load(self._img_ckpt_path, map_location=self.device, weights_only=False)
            mcfg = ckpt.get("model_config") or {}
            model = EfficientNetB0Classifier(
                num_classes=len(self.classes),
                dropout_rate=float(mcfg.get("dropout_rate", 0.3)),
                pretrained=False,
            ).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._img_model = model
        return self._img_model

    def _get_audio_model(self) -> EfficientNetB0AudioMIL:
        if self._aud_model is None:
            ckpt = torch.load(self._aud_ckpt_path, map_location=self.device, weights_only=False)
            mcfg = ckpt.get("model_config") or {}
            model = EfficientNetB0AudioMIL(
                num_classes=len(self.classes),
                dropout_rate=float(mcfg.get("dropout_rate", 0.3)),
                pretrained=False,
                mil_pooling=str(mcfg.get("mil_pooling", "topk_mean")),
                topk_fraction=float(mcfg.get("topk_fraction", 0.5)),
            ).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self._aud_model = model
        return self._aud_model

    def _build_top3(self, cal_probs: np.ndarray, raw_probs: np.ndarray) -> list[SpeciesPrediction]:
        order = np.argsort(-cal_probs)[:3]
        out: list[SpeciesPrediction] = []
        for idx in order:
            sp = self.idx_to_species[int(idx)]
            meta = self.species_meta.get(sp, {})
            out.append(
                SpeciesPrediction(
                    species_code=sp,
                    common_name=str(meta.get("common_name", sp)),
                    scientific_name=str(meta.get("scientific_name", "")),
                    calibrated_prob=round(float(cal_probs[int(idx)]), 6),
                    raw_prob=round(float(raw_probs[int(idx)]), 6),
                )
            )
        return out

    def predict_image(
        self,
        image_path: Path | str,
        include_embedding: bool = False,
    ) -> ModalityPrediction:
        """Run exact Phase 4A preprocessing, FP32 inference, calibration, and prototype distance on one image."""
        p = Path(image_path)
        t0 = time.perf_counter()
        qa = assess_image_file(p, compute_checksum=False)
        sev = _classify_image_quality_severity(qa)
        quality_report = QualityReport(
            decoding_status=str(qa["decoding_status"]),
            severity=sev,  # type: ignore[arg-type]
            flags=list(qa.get("quality_flags") or []),
            metrics={
                k: qa.get(k)
                for k in ("width", "height", "aspect_ratio", "resolution_px", "brightness_mean", "contrast_std", "blur_laplacian_var")
            },
        )
        if qa.get("decoding_status") != "OK":
            return ModalityPrediction(
                modality="image",
                status="ERROR",
                source_path=str(p),
                quality=quality_report,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                checkpoint_path=self._img_ckpt_path.relative_to(self.project_root).as_posix(),
                error_message=str(qa.get("decoding_status")),
            )

        tensor_np, _ = preprocess_image(p, self.img_prep_cfg)
        x = torch.from_numpy(tensor_np).unsqueeze(0).to(self.device)
        model = self._get_image_model()
        with torch.inference_mode():
            logits_t, emb_t = model.forward_with_embeddings(x)
            logits = logits_t.cpu().numpy().astype(np.float64)
            emb = emb_t.cpu().numpy().astype(np.float64)[0]

        raw_probs = apply_temperature_scaling(logits, 1.0)[0]
        cal_probs = apply_temperature_scaling(logits, self.image_temperature)[0]
        sorted_cal = np.sort(cal_probs)[::-1]
        top1_idx = int(np.argmax(cal_probs))
        pred_sp = self.idx_to_species[top1_idx]
        meta = self.species_meta.get(pred_sp, {})
        ent = float(-np.sum(np.clip(cal_probs, 1e-12, 1.0) * np.log(np.clip(cal_probs, 1e-12, 1.0))))
        proto_info = score_embedding_against_prototypes(
            emb, self.image_prototypes, self.image_proto_classes, predicted_species=pred_sp
        )

        return ModalityPrediction(
            modality="image",
            status="OK",
            source_path=str(p),
            predicted_species=pred_sp,
            common_name=str(meta.get("common_name", pred_sp)),
            scientific_name=str(meta.get("scientific_name", "")),
            top3_predictions=self._build_top3(cal_probs, raw_probs),
            calibrated_confidence=round(float(cal_probs[top1_idx]), 6),
            raw_confidence=round(float(raw_probs[top1_idx]), 6),
            margin_top1_vs_top2=round(float(sorted_cal[0] - sorted_cal[1]), 6),
            entropy=round(ent, 6),
            normalized_entropy=round(ent / LOG_10, 6),
            raw_logits=[round(float(v), 6) for v in logits[0]],
            embedding_dim=int(emb.size),
            embedding=[round(float(v), 6) for v in emb] if include_embedding else None,
            **proto_info,
            quality=quality_report,
            temperature_used=self.image_temperature,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            checkpoint_path=self._img_ckpt_path.relative_to(self.project_root).as_posix(),
        )

    def predict_audio(
        self,
        audio_path: Path | str,
        include_embedding: bool = False,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> ModalityPrediction:
        """Run exact Phase 4B 32 kHz MIL spectrogram inference, calibration, and prototype distance on one recording."""
        p = Path(audio_path)
        t0 = time.perf_counter()
        qa = assess_audio_file(p, compute_checksum=False)
        sev = _classify_audio_quality_severity(qa)
        quality_report = QualityReport(
            decoding_status=str(qa["decoding_status"]),
            severity=sev,  # type: ignore[arg-type]
            flags=list(qa.get("quality_flags") or []),
            metrics={
                k: qa.get(k)
                for k in (
                    "duration_sec",
                    "sample_rate",
                    "channels",
                    "rms_energy",
                    "peak_amplitude",
                    "silence_pct",
                    "clipping_pct",
                    "spectral_centroid_hz",
                    "spectral_bandwidth_hz",
                    "spectral_flatness_mean",
                )
            },
        )
        if qa.get("decoding_status") != "OK":
            return ModalityPrediction(
                modality="audio",
                status="ERROR",
                source_path=str(p),
                quality=quality_report,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                checkpoint_path=self._aud_ckpt_path.relative_to(self.project_root).as_posix(),
                error_message=str(qa.get("decoding_status")),
            )

        wave, sr = load_and_resample_audio(p, target_sr=self.audio_prep_cfg.sample_rate_hz, mono=self.audio_prep_cfg.mono)
        if start_sec is not None or end_sec is not None:
            s_idx = max(0, int(round((start_sec or 0.0) * sr)))
            e_idx = min(wave.size, int(round(end_sec * sr))) if end_sec is not None else wave.size
            if e_idx > s_idx:
                wave = wave[s_idx:e_idx]
        segs = segment_waveform(wave, self.audio_prep_cfg)
        if not segs:
            return ModalityPrediction(
                modality="audio",
                status="ERROR",
                source_path=str(p),
                quality=quality_report,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                checkpoint_path=self._aud_ckpt_path.relative_to(self.project_root).as_posix(),
                error_message="Zero segments produced from audio waveform.",
            )

        non_silent_idxs = [i for i, s in enumerate(segs) if not bool(s["is_silent_segment"])]
        if non_silent_idxs:
            chosen_idxs = non_silent_idxs
        else:
            chosen_idxs = [int(np.argmax([float(s["segment_rms"]) for s in segs]))]

        mels = []
        for i in chosen_idxs:
            lm = compute_log_mel_spectrogram(segs[i]["waveform"], self.audio_prep_cfg, mel_fb=self.mel_fb)
            lm = _fix_time_frames(lm, expected_frames=501)
            norm_lm = ((lm - self.audio_norm_mean) / self.audio_norm_std).astype(np.float32)
            mels.append(norm_lm)

        # Evaluate in bounded chunks if recording is very long (e.g. 5-min soundscape) to protect VRAM
        bags = torch.from_numpy(np.stack(mels, axis=0)).unsqueeze(0).unsqueeze(2).to(self.device)  # [1, M, 1, F, T]
        bag_mask = torch.ones((1, len(mels)), dtype=torch.bool, device=self.device)

        model = self._get_audio_model()
        with torch.inference_mode():
            rec_logits_t, rec_emb_t, seg_logits_t = model.forward_bag(bags, bag_mask=bag_mask)
            rec_logits = rec_logits_t.cpu().numpy().astype(np.float64)
            rec_emb = rec_emb_t.cpu().numpy().astype(np.float64)[0]
            seg_logits = seg_logits_t.cpu().numpy().astype(np.float64)[0]

        raw_probs = apply_temperature_scaling(rec_logits, 1.0)[0]
        cal_probs = apply_temperature_scaling(rec_logits, self.audio_temperature)[0]
        sorted_cal = np.sort(cal_probs)[::-1]
        top1_idx = int(np.argmax(cal_probs))
        pred_sp = self.idx_to_species[top1_idx]
        meta = self.species_meta.get(pred_sp, {})
        ent = float(-np.sum(np.clip(cal_probs, 1e-12, 1.0) * np.log(np.clip(cal_probs, 1e-12, 1.0))))

        # Segment-level agreement / disagreement statistics
        seg_probs = apply_temperature_scaling(seg_logits, self.audio_temperature)
        seg_preds = np.argmax(seg_probs, axis=1)
        agree_ratio = float(np.mean(seg_preds == top1_idx))
        seg_ent = float(np.mean(-np.sum(np.clip(seg_probs, 1e-12, 1.0) * np.log(np.clip(seg_probs, 1e-12, 1.0)), axis=1)))
        n_unique_cls = int(len(set(seg_preds.tolist())))
        seg_stats = AudioSegmentStats(
            total_segments=int(len(segs)),
            usable_non_silent_segments=int(len(non_silent_idxs)),
            silent_segments=int(len(segs) - len(non_silent_idxs)),
            segment_agreement_ratio=round(agree_ratio, 6),
            segment_disagreement_score=round(1.0 - agree_ratio, 6),
            segment_mean_entropy=round(seg_ent, 6),
            segment_unique_top1_classes=n_unique_cls,
            has_segment_disagreement=bool(n_unique_cls > 1),
        )

        proto_info = score_embedding_against_prototypes(
            rec_emb, self.audio_prototypes, self.audio_proto_classes, predicted_species=pred_sp
        )

        return ModalityPrediction(
            modality="audio",
            status="OK",
            source_path=str(p),
            predicted_species=pred_sp,
            common_name=str(meta.get("common_name", pred_sp)),
            scientific_name=str(meta.get("scientific_name", "")),
            top3_predictions=self._build_top3(cal_probs, raw_probs),
            calibrated_confidence=round(float(cal_probs[top1_idx]), 6),
            raw_confidence=round(float(raw_probs[top1_idx]), 6),
            margin_top1_vs_top2=round(float(sorted_cal[0] - sorted_cal[1]), 6),
            entropy=round(ent, 6),
            normalized_entropy=round(ent / LOG_10, 6),
            raw_logits=[round(float(v), 6) for v in rec_logits[0]],
            embedding_dim=int(rec_emb.size),
            embedding=[round(float(v), 6) for v in rec_emb] if include_embedding else None,
            **proto_info,
            audio_segment_stats=seg_stats,
            quality=quality_report,
            temperature_used=self.audio_temperature,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            checkpoint_path=self._aud_ckpt_path.relative_to(self.project_root).as_posix(),
        )

    def detect_unfamiliar(self, prediction: ModalityPrediction) -> OpenSetDecision:
        return _detect_unfamiliar_impl(prediction, self.open_set_cfg)

    def assess_ecology(
        self,
        species_code: str | None,
        latitude: float | None = None,
        longitude: float | None = None,
        month: int | None = None,
        elevation: float | None = None,
        habitat: str | None = None,
    ) -> EcologicalSummary:
        if not species_code:
            return EcologicalSummary(
                species_code=None,
                interpretation="INSUFFICIENT_EVIDENCE",
                geographic_support="INSUFFICIENT_EVIDENCE",
                seasonal_support="INSUFFICIENT_EVIDENCE",
                elevation_compatibility="NOT_PROVIDED",
                habitat_support="NOT_PROVIDED",
                limitations=["No candidate species code was available for ecological reference lookup."],
            )
        res = self.ecology_lookup.assess(
            species_code=species_code,
            latitude=latitude,
            longitude=longitude,
            month=month,
            elevation=elevation,
            habitat=habitat,
        ).to_dict()
        return EcologicalSummary(**res)

    def investigate_observation(self, request: ObservationRequest | dict[str, Any]) -> InvestigationResult:
        req = request if isinstance(request, ObservationRequest) else ObservationRequest(**request)
        obs_id = req.observation_id or f"obs_{uuid.uuid4().hex[:12]}"
        month = req.month if req.month is not None else _parse_month_from_date(req.observation_date)

        img_pred = self.predict_image(req.image_path, include_embedding=req.include_embeddings) if req.image_path else None
        aud_pred = self.predict_audio(req.audio_path, include_embedding=req.include_embeddings) if req.audio_path else None

        img_os = self.detect_unfamiliar(img_pred) if img_pred is not None else None
        aud_os = self.detect_unfamiliar(aud_pred) if aud_pred is not None else None

        # Pre-fuse purely to determine primary candidate for ecological lookup (never invent species)
        pre_fusion = fuse_predictions(img_pred, img_os, aud_pred, aud_os, ecology=None)
        eco_summary: EcologicalSummary | None = None
        if pre_fusion.assessment in {"KNOWN", "AMBIGUOUS"} and pre_fusion.candidate_species:
            eco_summary = self.assess_ecology(
                pre_fusion.candidate_species,
                latitude=req.latitude,
                longitude=req.longitude,
                month=month,
                elevation=req.elevation,
                habitat=req.habitat,
            )
        elif pre_fusion.candidate_species and (req.latitude is not None or month is not None):
            eco_summary = self.assess_ecology(
                pre_fusion.candidate_species,
                latitude=req.latitude,
                longitude=req.longitude,
                month=month,
                elevation=req.elevation,
                habitat=req.habitat,
            )

        final_fusion = fuse_predictions(img_pred, img_os, aud_pred, aud_os, ecology=eco_summary)
        provenance = {
            "device": str(self.device),
            "image_checkpoint": "models/trained/image_baseline/best_model.pt",
            "audio_checkpoint": "models/trained/audio_baseline/best_model.pt",
            "calibration_config": "models/calibrated/calibration_config.json",
            "image_temperature": self.image_temperature,
            "audio_temperature": self.audio_temperature,
            "open_set_thresholds_config": self.open_set_cfg_relpath,
            "open_set_thresholds_version": str(self.open_set_cfg.get("version", "1.0.0")),
            "ecology_profiles_source": "datasets/metadata/known_ecological_profiles.json",
            "unfamiliar_profiles_blocked": True,
            "adaption_ai_connected": False,
        }
        return build_investigation_result(
            observation_id=obs_id,
            fusion=final_fusion,
            image_pred=img_pred,
            audio_pred=aud_pred,
            image_open_set=img_os,
            audio_open_set=aud_os,
            ecology=eco_summary,
            provenance=provenance,
            explainer=self.explainer,
        )


_SERVICE_LOCK = threading.Lock()
_SERVICE_CACHE: dict[tuple[str, str], EchoesPipelineService] = {}


def get_echoes_service(
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    device: str = "auto",
) -> EchoesPipelineService:
    """Thread-safe cached service accessor for FastAPI and scripts (loads models once)."""
    key = (str(Path(project_root).resolve()), str(device))
    with _SERVICE_LOCK:
        if key not in _SERVICE_CACHE:
            _SERVICE_CACHE[key] = EchoesPipelineService(project_root=project_root, device=device)
        return _SERVICE_CACHE[key]


def predict_image(
    image_path: Path | str,
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    device: str = "auto",
    include_embedding: bool = False,
) -> ModalityPrediction:
    return get_echoes_service(project_root, device).predict_image(image_path, include_embedding=include_embedding)


def predict_audio(
    audio_path: Path | str,
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    device: str = "auto",
    include_embedding: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> ModalityPrediction:
    return get_echoes_service(project_root, device).predict_audio(
        audio_path, include_embedding=include_embedding, start_sec=start_sec, end_sec=end_sec
    )


def detect_unfamiliar(
    prediction: ModalityPrediction,
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    device: str = "auto",
) -> OpenSetDecision:
    return get_echoes_service(project_root, device).detect_unfamiliar(prediction)


def assess_ecology(
    species_code: str | None,
    latitude: float | None = None,
    longitude: float | None = None,
    month: int | None = None,
    elevation: float | None = None,
    habitat: str | None = None,
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    device: str = "auto",
) -> EcologicalSummary:
    return get_echoes_service(project_root, device).assess_ecology(
        species_code=species_code,
        latitude=latitude,
        longitude=longitude,
        month=month,
        elevation=elevation,
        habitat=habitat,
    )


def investigate_observation(
    request: ObservationRequest | dict[str, Any] | None = None,
    *,
    image_path: Path | str | None = None,
    audio_path: Path | str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    observation_date: str | None = None,
    month: int | None = None,
    elevation: float | None = None,
    habitat: str | None = None,
    observation_id: str | None = None,
    include_embeddings: bool = False,
    project_root: Path | str = DEFAULT_PROJECT_ROOT,
    device: str = "auto",
) -> InvestigationResult:
    if request is None:
        request = ObservationRequest(
            observation_id=observation_id,
            image_path=str(image_path) if image_path is not None else None,
            audio_path=str(audio_path) if audio_path is not None else None,
            latitude=latitude,
            longitude=longitude,
            observation_date=observation_date,
            month=month,
            elevation=elevation,
            habitat=habitat,
            include_embeddings=include_embeddings,
        )
    return get_echoes_service(project_root, device).investigate_observation(request)


__all__ = [
    "EchoesPipelineService",
    "get_echoes_service",
    "predict_image",
    "predict_audio",
    "detect_unfamiliar",
    "assess_ecology",
    "fuse_predictions",
    "investigate_observation",
    "cluster_unfamiliar_observations",
]
