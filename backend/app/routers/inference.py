"""Multipart image, audio & multimodal investigation endpoints."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from backend.app.config import BackendSettings
from backend.app.db.repository import save_investigation_result
from backend.app.deps import (
    enforce_rate_limit,
    get_db,
    get_inference_semaphore,
    get_pipeline_service,
    get_settings_dep,
)
from backend.app.schemas import ApiResponse
from backend.app.services.validation import (
    make_request_temp_dir,
    save_and_validate_audio_upload,
    save_and_validate_image_upload,
    validate_coordinates,
)
from echoes.investigation.schemas import ObservationRequest

if TYPE_CHECKING:
    from echoes.investigation.onnx_service import EchoesOnnxPipelineService
    from echoes.investigation.service import EchoesPipelineService

router = APIRouter(prefix="/api", tags=["Inference & Investigation"])


@router.post("/predict/image", response_model=ApiResponse[dict])
async def predict_image_endpoint(
    request: Request,
    image: UploadFile = File(..., description="Bird or wildlife photograph (JPG, JPEG, PNG)."),
    session_id: str = Depends(enforce_rate_limit),
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    sem: asyncio.Semaphore = Depends(get_inference_semaphore),
) -> ApiResponse[dict]:
    """Run image preprocessing, calibrated classification, and open-set detection (stateless)."""
    with make_request_temp_dir() as tmp_dir_str:
        from pathlib import Path

        img_path = await save_and_validate_image_upload(image, settings, Path(tmp_dir_str))
        async with sem:
            pred = await run_in_threadpool(svc.predict_image, img_path, False)
            pred.source_path = Path(image.filename or "upload.jpg").name
            os_dec = await run_in_threadpool(svc.detect_unfamiliar, pred)
        return ApiResponse(
            request_id=request.state.request_id,
            session_id=session_id,
            data={
                "prediction": pred.model_dump(exclude={"embedding"}),
                "open_set": os_dec.model_dump(),
            },
        )


@router.post("/predict/audio", response_model=ApiResponse[dict])
async def predict_audio_endpoint(
    request: Request,
    audio: UploadFile = File(..., description="Wildlife recording (WAV, OGG, MP3)."),
    session_id: str = Depends(enforce_rate_limit),
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    sem: asyncio.Semaphore = Depends(get_inference_semaphore),
) -> ApiResponse[dict]:
    """Run 32kHz MIL spectrogram classification and open-set/noise detection (stateless)."""
    with make_request_temp_dir() as tmp_dir_str:
        from pathlib import Path

        aud_path = await save_and_validate_audio_upload(audio, settings, Path(tmp_dir_str))
        async with sem:
            pred = await run_in_threadpool(svc.predict_audio, aud_path, False)
            pred.source_path = Path(audio.filename or "upload.wav").name
            os_dec = await run_in_threadpool(svc.detect_unfamiliar, pred)
        return ApiResponse(
            request_id=request.state.request_id,
            session_id=session_id,
            data={
                "prediction": pred.model_dump(exclude={"embedding"}),
                "open_set": os_dec.model_dump(),
            },
        )


@router.post("/investigate", response_model=ApiResponse[dict])
async def investigate_endpoint(
    request: Request,
    image: UploadFile | None = File(default=None, description="Optional bird photograph (JPG, JPEG, PNG)."),
    audio: UploadFile | None = File(default=None, description="Optional audio recording (WAV, OGG, MP3)."),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    observation_timestamp: str | None = Form(default=None),
    location_name: str | None = Form(default=None),
    user_notes: str | None = Form(default=None),
    session_id: str = Depends(enforce_rate_limit),
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    sem: asyncio.Semaphore = Depends(get_inference_semaphore),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """Run complete multimodal open-set, fusion, ecological assessment & DB persistence."""
    if image is None and audio is None:
        raise HTTPException(
            status_code=422,
            detail="At least one media upload ('image' or 'audio') is required for investigation.",
        )

    validate_coordinates(latitude, longitude)
    t_start = time.perf_counter()
    obs_id = f"obs_{uuid.uuid4().hex[:12]}"

    with make_request_temp_dir() as tmp_dir_str:
        from pathlib import Path

        tmp_dir = Path(tmp_dir_str)
        img_path = await save_and_validate_image_upload(image, settings, tmp_dir) if image is not None else None
        aud_path = await save_and_validate_audio_upload(audio, settings, tmp_dir) if audio is not None else None

        obs_req = ObservationRequest(
            observation_id=obs_id,
            image_path=str(img_path) if img_path is not None else None,
            audio_path=str(aud_path) if aud_path is not None else None,
            latitude=latitude,
            longitude=longitude,
            observation_date=observation_timestamp,
            include_embeddings=True,
        )
        async with sem:
            result = await run_in_threadpool(svc.investigate_observation, obs_req)
        if result.image_evidence is not None and image is not None:
            result.image_evidence.source_path = Path(image.filename or "upload.jpg").name
        if result.audio_evidence is not None and audio is not None:
            result.audio_evidence.source_path = Path(audio.filename or "upload.wav").name

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        modality_label = (
            "multimodal" if (img_path is not None and aud_path is not None) else ("image" if img_path else "audio")
        )
        save_investigation_result(
            db,
            session_id=session_id,
            result=result,
            modality_label=modality_label,
            image_filename=Path(image.filename).name if image and image.filename else None,
            audio_filename=Path(audio.filename).name if audio and audio.filename else None,
            latitude=latitude,
            longitude=longitude,
            location_name=location_name,
            observation_timestamp=observation_timestamp,
            user_notes=user_notes,
            processing_time_ms=elapsed_ms,
        )

    payload = result.model_dump(
        exclude={"image_evidence": {"embedding"}, "audio_evidence": {"embedding"}}
    )
    payload["location_name"] = location_name
    payload["observation_timestamp"] = observation_timestamp
    payload["user_notes"] = user_notes
    payload["processing_time_ms"] = elapsed_ms
    payload["top_three_candidates"] = payload.get("top3_per_modality")
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=payload,
    )
