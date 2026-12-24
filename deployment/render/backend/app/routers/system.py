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
    """Load verified Phase 10A/10B/10D/13F Adaption metrics without secrets or host paths."""
    candidates = [
        project_root / "reports" / "adaption_validation_summary.json",
        project_root / "datasets" / "adaption" / "validated" / "validation_summary.json",
    ]
    final_summary_path = project_root / "datasets" / "adaption" / "final" / "final_dataset_summary.json"
    adapter_meta_path = project_root / "reports" / "phase10d_adapter_metadata.json"
    eval_summary_path = project_root / "reports" / "phase13f_adaption_summary.json"
    trainer_state_path = project_root / "models" / "trained" / "adaption" / "extracted" / "trainer_state.json"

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

    training_info: dict[str, Any] = {"completed": False}
    if adapter_meta_path.is_file():
        try:
            mdata = json.loads(adapter_meta_path.read_text(encoding="utf-8"))
            tr = mdata.get("training_run") or {}
            hp = tr.get("best_hyperparams") or {}
            training_info = {
                "completed": tr.get("status") == "succeeded",
                "run_id": tr.get("id"),
                "dataset_id": tr.get("dataset_id"),
                "model_name": mdata.get("expected_model_name"),
                "base_model": tr.get("model"),
                "fine_tuning_method": "LoRA (Instruction SFT)",
                "lora_r": hp.get("lora_r"),
                "lora_alpha": hp.get("lora_alpha"),
                "learning_rate": hp.get("learning_rate"),
                "epochs": hp.get("n_epochs"),
                "platform_reported_win_rate": tr.get("best_win_rate"),
                "completed_at_utc": tr.get("completed_at"),
                "adapter_downloaded": bool(tr.get("download_available", False)),
                "hosted_inference_available": bool(
                    (mdata.get("hosted_inference_investigation") or {}).get("adaption_ai_inference_connected", False)
                ),
            }
        except (OSError, json.JSONDecodeError):
            pass

    training_curve: list[dict[str, Any]] = []
    if trainer_state_path.is_file():
        try:
            ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
            for row in ts.get("log_history") or []:
                if "loss" in row or "eval_loss" in row:
                    training_curve.append(
                        {
                            "step": row.get("step"),
                            "epoch": row.get("epoch"),
                            "loss": row.get("loss"),
                            "eval_loss": row.get("eval_loss"),
                            "learning_rate": row.get("learning_rate"),
                        }
                    )
        except (OSError, json.JSONDecodeError):
            training_curve = []

    offline_eval: dict[str, Any] = {"completed": False}
    if eval_summary_path.is_file():
        try:
            edata = json.loads(eval_summary_path.read_text(encoding="utf-8"))
            if not training_curve and isinstance(edata.get("training_curve"), list):
                training_curve = edata["training_curve"]
            ft_metrics = (edata.get("approaches") or {}).get("adaption_finetuned_lora") or {}
            evaluated_records = int(ft_metrics.get("evaluated_count") or 0)
            holdout_total = int(edata.get("holdout_total_records") or 342)
            pending_records = max(0, holdout_total - evaluated_records)
            if evaluated_records >= holdout_total and holdout_total > 0:
                eval_status = "completed"
            elif evaluated_records > 0:
                eval_status = "pilot_completed_full_pending"
            else:
                eval_status = "pending"
            if evaluated_records > 0:
                offline_eval = {
                    "completed": True,
                    "evaluation_status": eval_status,
                    "evaluated_records_count": evaluated_records,
                    "pending_records_count": pending_records,
                    "generated_at_utc": edata.get("generated_at_utc"),
                    "holdout_total_records": holdout_total,
                    "holdout_isolation": {
                        "holdout_records": (edata.get("holdout_isolation") or {}).get("holdout_records"),
                        "isolated": (edata.get("holdout_isolation") or {}).get("isolated"),
                    },
                    "platform_reported_win_rate": edata.get("platform_reported_win_rate"),
                    "approaches": edata.get("approaches", {}),
                    "representative_examples": edata.get("representative_examples", []),
                    "runtime_load_status": {
                        k: v
                        for k, v in (edata.get("runtime_load_status") or {}).items()
                        if k != "adapter_dir"
                    },
                }
        except (OSError, json.JSONDecodeError):
            pass

    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return {
                    "available": True,
                    "source_path": str(path.relative_to(project_root)).replace("\\", "/"),
                    "dataset_name": data.get("platform_reported_metrics", {}).get("dataset_name"),
                    "dataset_id": training_info.get("dataset_id") or data.get("platform_reported_metrics", {}).get("dataset_id"),
                    "adaption_inference_model_connected": bool(
                        data.get("adaption_inference_model_connected", False)
                    ),
                    "fine_tuning_started": bool(training_info.get("completed", False) or data.get("fine_tuning_started", False)),
                    "dataset_adaptation_completed": True,
                    "model_training_completed": bool(training_info.get("completed", False)),
                    "offline_evaluation_completed": bool(offline_eval.get("completed", False)),
                    "platform_reported_metrics": data.get("platform_reported_metrics", {}),
                    "locally_measured_metrics": data.get("locally_measured_metrics", {}),
                    "fine_tuning_readiness": data.get("fine_tuning_readiness", {}),
                    "final_curated_dataset": final_curated,
                    "training_run": training_info,
                    "training_curve": training_curve,
                    "offline_evaluation": offline_eval,
                    "sources": data.get("sources", {}),
                }
            except (OSError, json.JSONDecodeError):
                break
    return {
        "available": False,
        "adaption_inference_model_connected": False,
        "fine_tuning_started": bool(training_info.get("completed", False)),
        "dataset_adaptation_completed": bool(final_curated.get("available", False)),
        "model_training_completed": bool(training_info.get("completed", False)),
        "offline_evaluation_completed": bool(offline_eval.get("completed", False)),
        "platform_reported_metrics": {},
        "locally_measured_metrics": {},
        "fine_tuning_readiness": {},
        "final_curated_dataset": final_curated,
        "training_run": training_info,
        "training_curve": training_curve,
        "offline_evaluation": offline_eval,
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
            "explanation_provider": {
                "configured_mode": settings.explanation_provider,
                "active_provider": getattr(getattr(svc, "explainer", None), "provider_name", "deterministic_evidence_engine_v2"),
                "live_inference_connected": getattr(getattr(svc, "explainer", None), "provider_name", "") in {"adaption_ai_inference", "adaption_ai_gemma_lora"},
            },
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
                "adaption_ai_connected": svc.explainer.provider_name in {"adaption_ai_inference", "adaption_ai_gemma_lora"},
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
    """Return verified Phase 10A/10B/10D/13F Adaption AI metrics with separated status flags."""
    metrics = _load_adaption_validation_metrics(settings.project_root)
    live_conn = svc.explainer.provider_name in {"adaption_ai_inference", "adaption_ai_gemma_lora"}
    metrics["adaption_ai_connected"] = live_conn
    metrics["live_inference_connected"] = live_conn
    metrics["active_explanation_provider"] = svc.explainer.provider_name
    metrics["configured_explanation_mode"] = settings.explanation_provider
    metrics["deterministic_fallback_active"] = not live_conn
    metrics["score_distinction_note"] = (
        "Platform win rate (95.35%) and checklist scores reflect Adaption AI rubric scoring; "
        "local offline evaluation strictly measures JSON validity, ECHOES schema compliance, label agreement, "
        "and deterministic scientific guardrails on the isolated 342-record holdout."
    )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=metrics,
    )


@router.get("/adaption/evaluation", response_model=ApiResponse[dict])
def adaption_evaluation_summary(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return sanitized Phase 13F offline evaluation summary, model comparison, and loss curve."""
    metrics = _load_adaption_validation_metrics(settings.project_root)
    live_conn = svc.explainer.provider_name in {"adaption_ai_inference", "adaption_ai_gemma_lora"}
    tr = metrics.get("training_run") or {}
    ev = metrics.get("offline_evaluation") or {}
    cur = (metrics.get("final_curated_dataset") or {}).get("composition") or {}
    eval_status = str(ev.get("evaluation_status") or ("completed" if ev.get("completed") else "pending"))
    eval_count = int(ev.get("evaluated_records_count") or 0)
    holdout_total = int(ev.get("holdout_total_records") or 342)
    payload = {
        "statuses": {
            "dataset_adaptation_completed": bool(metrics.get("dataset_adaptation_completed", False)),
            "model_training_completed": bool(metrics.get("model_training_completed", False)),
            "offline_evaluation_completed": bool(metrics.get("offline_evaluation_completed", False)),
            "pilot_evaluation_completed": eval_count > 0,
            "full_holdout_evaluation_completed": eval_count >= holdout_total and holdout_total > 0,
            "evaluation_status": eval_status,
            "live_inference_connected": live_conn,
            "deterministic_fallback_active": not live_conn,
        },
        "active_explanation_provider": svc.explainer.provider_name,
        "configured_explanation_mode": settings.explanation_provider,
        "hosted_inference_available": bool(tr.get("hosted_inference_available", False)),
        "local_evaluation_available": bool(ev.get("completed", False)),
        "training_overview": tr,
        "dataset_pipeline": {
            "original_training_examples": 1709,
            "adaption_generated_records": (metrics.get("locally_measured_metrics") or {}).get("total_adapted_records", 2409),
            "enhanced_records_accepted": cur.get("enhanced_incorporated", 207),
            "rejected_records_excluded": (metrics.get("locally_measured_metrics") or {}).get("rejected_records", 2202),
            "baseline_records_retained": cur.get("baseline_retained", 1502),
            "final_curated_training_examples": cur.get("final_dataset_total", 1709),
            "isolated_evaluation_examples": ev.get("holdout_total_records", 342),
        },
        "training_curve": metrics.get("training_curve", []),
        "offline_evaluation": ev,
    }
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=payload,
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
