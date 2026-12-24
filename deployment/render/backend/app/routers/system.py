"""System health, readiness, model metadata & species taxonomy endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
import yaml

from backend.app.config import BackendSettings
from backend.app.deps import get_db, get_pipeline_service, get_settings_dep, resolve_session_id
from backend.app.schemas import ApiResponse

if TYPE_CHECKING:
    from echoes.investigation.onnx_service import EchoesOnnxPipelineService
    from echoes.investigation.service import EchoesPipelineService

router = APIRouter(prefix="/api", tags=["System & Taxonomy"])


def _load_adaption_validation_metrics(project_root: Path) -> dict[str, Any]:
    """Load verified Phase 10A validation & Phase 10B final curated dataset metrics from disk."""
    candidates = [
        project_root / "reports" / "adaption_validation_summary.json",
        project_root / "datasets" / "adaption" / "validated" / "validation_summary.json",
    ]
    final_summary_path = project_root / "datasets" / "adaption" / "final" / "final_dataset_summary.json"
    final_curated: dict[str, Any] = {}
    if final_summary_path.is_file():
        try:
            fdata = json.loads(final_summary_path.read_text(encoding="utf-8"))
            final_curated = {
                "available": True,
                "source_path": str(final_summary_path.relative_to(project_root)).replace("\\", "/"),
                "composition": fdata.get("composition", {}),
                "validation": fdata.get("validation", {}),
                "distributions": fdata.get("distributions", {}),
                "exports": fdata.get("exports", {}),
                "fine_tuning_readiness": fdata.get("fine_tuning_readiness", {}),
            }
        except (OSError, json.JSONDecodeError):
            final_curated = {"available": False}

    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return {
                    "available": True,
                    "source_path": str(path.relative_to(project_root)).replace("\\", "/"),
                    "dataset_name": data.get("platform_reported_metrics", {}).get("dataset_name"),
                    "dataset_id": data.get("platform_reported_metrics", {}).get("dataset_id"),
                    "adaption_inference_model_connected": bool(
                        data.get("adaption_inference_model_connected", False)
                    ),
                    "fine_tuning_started": bool(data.get("fine_tuning_started", False)),
                    "platform_reported_metrics": data.get("platform_reported_metrics", {}),
                    "locally_measured_metrics": data.get("locally_measured_metrics", {}),
                    "fine_tuning_readiness": data.get("fine_tuning_readiness", {}),
                    "final_curated_dataset": final_curated,
                    "sources": data.get("sources", {}),
                }
            except (OSError, json.JSONDecodeError):
                break
    return {
        "available": False,
        "adaption_inference_model_connected": False,
        "fine_tuning_started": False,
        "platform_reported_metrics": {},
        "locally_measured_metrics": {},
        "fine_tuning_readiness": {},
        "final_curated_dataset": final_curated,
        "sources": {},
    }


def _runtime_version_label(runtime_kind: str) -> str:
    if runtime_kind == "onnx":
        import onnxruntime as ort

        return f"onnxruntime-{ort.__version__}"
    import torch

    return str(torch.__version__)


@router.get("/health", response_model=ApiResponse[dict])
def health_check(request: Request, settings: BackendSettings = Depends(get_settings_dep)) -> ApiResponse[dict]:
    """Liveness probe returning basic service state (no heavy inference)."""
    runtime_kind = getattr(request.app.state, "inference_runtime", settings.resolved_inference_runtime)
    return ApiResponse(
        request_id=request.state.request_id,
        data={
            "status": "healthy",
            "service": settings.app_name,
            "version": settings.app_version,
            "environment": settings.env,
            "inference_runtime": runtime_kind,
            "torch_version": _runtime_version_label(runtime_kind),
        },
    )


@router.get("/ready", response_model=ApiResponse[dict])
def readiness_check(
    request: Request,
    db=Depends(get_db),
    settings: BackendSettings = Depends(get_settings_dep),
) -> ApiResponse[dict]:
    """Readiness probe verifying SQLite/DB connection, artifact integrity, and loaded models."""
    db.execute(text("SELECT 1"))
    db_mgr = getattr(request.app.state, "db_manager", None)
    svc: "EchoesPipelineService | EchoesOnnxPipelineService | None" = getattr(
        request.app.state, "echoes_service", None
    )
    artifact_report = getattr(request.app.state, "artifact_status", {})
    ready = bool(
        svc is not None
        and artifact_report.get("status") == "OK"
        and getattr(svc, "_img_model", None) is not None
        and getattr(svc, "_aud_model", None) is not None
    )
    return ApiResponse(
        request_id=request.state.request_id,
        data={
            "ready": ready,
            "database_connected": True,
            "database_backend": getattr(db_mgr, "backend_name", "unknown"),
            "artifacts_verified": artifact_report.get("status") == "OK",
            "verified_artifact_count": artifact_report.get("verified_count", 0),
            "models_loaded": {
                "image": bool(svc and getattr(svc, "_img_model", None) is not None),
                "audio": bool(svc and getattr(svc, "_aud_model", None) is not None),
            },
            "device": str(svc.device) if svc else settings.device,
            "inference_runtime": getattr(request.app.state, "inference_runtime", settings.resolved_inference_runtime),
        },
    )


@router.get("/model-info", response_model=ApiResponse[dict])
def model_info(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return active checkpoints, scalar calibration temperatures, open-set thresholds, and provider state."""
    runtime_kind = getattr(request.app.state, "inference_runtime", settings.resolved_inference_runtime)
    img_ckpt = (
        "models/onnx/image_model.onnx"
        if runtime_kind == "onnx"
        else "models/trained/image_baseline/best_model.pt"
    )
    aud_ckpt = (
        "models/onnx/audio_segment_model.onnx"
        if runtime_kind == "onnx"
        else "models/trained/audio_baseline/best_model.pt"
    )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "device": str(svc.device),
            "inference_runtime": runtime_kind,
            "num_known_classes": len(svc.classes),
            "classes": svc.classes,
            "image_model": {
                "architecture": "EfficientNet-B0",
                "checkpoint": img_ckpt,
                "temperature": svc.image_temperature,
                "input_size": [224, 224],
                "open_set_thresholds": svc.open_set_cfg["modalities"]["image"],
            },
            "audio_model": {
                "architecture": "EfficientNet-B0 MIL (topk_mean)",
                "checkpoint": aud_ckpt,
                "temperature": svc.audio_temperature,
                "sample_rate_hz": svc.audio_prep_cfg.sample_rate_hz,
                "n_mels": svc.audio_prep_cfg.n_mels,
                "segment_duration_sec": svc.audio_prep_cfg.segment_duration_sec,
                "open_set_thresholds": svc.open_set_cfg["modalities"]["audio"],
            },
            "ecological_lookup": {
                "source": "datasets/metadata/known_ecological_profiles.json",
                "unfamiliar_profiles_blocked": True,
            },
            "explanation_provider": {
                "configured_mode": settings.explanation_provider,
                "active_provider": svc.explainer.provider_name,
                "adaption_ai_connected": svc.explainer.provider_name == "adaption_ai_inference",
                "adaption_dataset_validation": _load_adaption_validation_metrics(settings.project_root),
            },
        },
    )


@router.get("/adaption/metrics", response_model=ApiResponse[dict])
def adaption_validation_metrics(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return verified Phase 10A Adaption AI dataset validation metrics alongside platform scores."""
    metrics = _load_adaption_validation_metrics(settings.project_root)
    metrics["adaption_ai_connected"] = svc.explainer.provider_name == "adaption_ai_inference"
    metrics["score_distinction_note"] = (
        "Platform quality scores reflect Adaption AI checklist rubrics; local validation metrics "
        "enforce strict ECHOES schema invariants, enum boundaries, provenance matching, and ecological consistency."
    )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=metrics,
    )


@router.get("/species", response_model=ApiResponse[dict])
def list_species(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return metadata for the 10 known operational Western Ghats & Nilgiris species."""
    species_yaml = yaml.safe_load((settings.project_root / "configs" / "species.yaml").read_text(encoding="utf-8"))
    by_code = {str(s["primary_label"]): s for s in (species_yaml.get("species") or [])}
    items = []
    for sp_code in svc.classes:
        meta = svc.species_meta.get(sp_code, {})
        yml = by_code.get(sp_code, {})
        items.append(
            {
                "species_code": sp_code,
                "class_idx": meta.get("class_idx"),
                "common_name": meta.get("common_name") or yml.get("common_name", sp_code),
                "scientific_name": meta.get("scientific_name") or yml.get("scientific_name", ""),
                "order": yml.get("ebird_order", ""),
                "family": yml.get("ebird_family", ""),
                "role": "KNOWN",
            }
        )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "region_focus": ["Western Ghats", "Nilgiris"],
            "total_known_species": len(items),
            "open_set_categories": [
                "KNOWN",
                "AMBIGUOUS",
                "POTENTIALLY_UNFAMILIAR",
                "NOISE",
                "INSUFFICIENT_EVIDENCE",
            ],
            "species": items,
        },
    )
