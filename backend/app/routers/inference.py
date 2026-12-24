"""Multipart image, audio & multimodal investigation endpoints."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.config import BackendSettings
from backend.app.db.repository import (
    find_exact_duplicate_observation,
    find_near_duplicate_image,
    find_partial_media_reuse,
    save_investigation_result,
)
from backend.app.deps import (
    enforce_rate_limit,
    get_db,
    get_inference_semaphore,
    get_pipeline_service,
    get_settings_dep,
)
from backend.app.schemas import ApiResponse
from backend.app.services.validation import (
    build_evidence_fingerprint,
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
        img_upload = await save_and_validate_image_upload(image, settings, Path(tmp_dir_str))
        async with sem:
            pred = await run_in_threadpool(svc.predict_image, img_upload.path, False)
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
        aud_upload = await save_and_validate_audio_upload(audio, settings, Path(tmp_dir_str))
        async with sem:
            pred = await run_in_threadpool(svc.predict_audio, aud_upload.path, False)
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


def _duplicate_response_payload(
    existing_obs: Any,
    existing_payload: dict[str, Any] | None,
    evidence_fingerprint: str,
) -> dict[str, Any]:
    payload = dict(existing_payload) if existing_payload else {"observation_id": existing_obs.id}
    payload["created_at"] = existing_obs.created_at.isoformat()
    payload["latitude"] = existing_obs.latitude
    payload["longitude"] = existing_obs.longitude
    payload["location_name"] = existing_obs.location_name
    payload["observation_timestamp"] = existing_obs.observation_timestamp
    payload["user_notes"] = existing_obs.user_notes
    payload["processing_time_ms"] = existing_obs.processing_time_ms
    payload["top_three_candidates"] = payload.get("top3_per_modality")
    payload["duplicate_detected"] = True
    payload["duplication_status"] = "exact_duplicate"
    payload["is_duplicate"] = True
    payload["is_independent_evidence"] = False
    payload["duplicate_of_observation_id"] = existing_obs.id
    payload["existing_observation_id"] = existing_obs.id
    payload["evidence_fingerprint"] = evidence_fingerprint
    payload["duplicate_message"] = (
        "Duplicate evidence detected. This evidence has already been investigated in your current session."
    )
    payload["existing_observation"] = {
        "observation_id": existing_obs.id,
        "created_at": existing_obs.created_at.isoformat(),
        "assessment": existing_obs.assessment,
        "candidate_species": existing_obs.candidate_species,
        "common_name": existing_obs.common_name,
        "scientific_name": existing_obs.scientific_name,
        "confidence": existing_obs.confidence,
        "investigation_priority": existing_obs.investigation_priority,
        "location_name": existing_obs.location_name,
    }
    return payload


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
    allow_duplicate_record: bool = Form(default=False),
    session_id: str = Depends(enforce_rate_limit),
    settings: BackendSettings = Depends(get_settings_dep),
    svc: "EchoesPipelineService | EchoesOnnxPipelineService" = Depends(get_pipeline_service),
    sem: asyncio.Semaphore = Depends(get_inference_semaphore),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """Run complete multimodal open-set, fusion, ecological assessment, duplicate check & DB persistence."""
    if image is None and audio is None:
        raise HTTPException(
            status_code=422,
            detail="At least one media upload ('image' or 'audio') is required for investigation.",
        )

    validate_coordinates(latitude, longitude)
    t_start = time.perf_counter()
    obs_id = f"obs_{uuid.uuid4().hex[:12]}"

    with make_request_temp_dir() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        img_upload = await save_and_validate_image_upload(image, settings, tmp_dir) if image is not None else None
        aud_upload = await save_and_validate_audio_upload(audio, settings, tmp_dir) if audio is not None else None

        img_sha = img_upload.sha256 if img_upload is not None else None
        aud_sha = aud_upload.sha256 if aud_upload is not None else None
        img_phash = img_upload.phash if img_upload is not None else None
        fingerprint = build_evidence_fingerprint(img_sha, aud_sha)

        existing_obs, existing_payload = find_exact_duplicate_observation(
            db, session_id=session_id, evidence_fingerprint=fingerprint
        )
        if existing_obs is not None and not allow_duplicate_record:
            assert fingerprint is not None
            return ApiResponse(
                request_id=request.state.request_id,
                session_id=session_id,
                data=_duplicate_response_payload(existing_obs, existing_payload, fingerprint),
            )

        reused_media = find_partial_media_reuse(
            db, session_id=session_id, image_sha256=img_sha, audio_sha256=aud_sha
        )
        near_dup = (
            find_near_duplicate_image(db, session_id=session_id, image_phash=img_phash, image_sha256=img_sha)
            if existing_obs is None
            else None
        )

        obs_req = ObservationRequest(
            observation_id=obs_id,
            image_path=str(img_upload.path) if img_upload is not None else None,
            audio_path=str(aud_upload.path) if aud_upload is not None else None,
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

        if existing_obs is not None and allow_duplicate_record:
            is_dup = True
            dup_of = existing_obs.id
            dup_status = "linked_revision"
            is_indep = False
            result.warnings.append(
                f"Linked metadata revision of duplicate evidence {existing_obs.id}; excluded from independent evidence counts."
            )
        elif reused_media:
            is_dup = False
            dup_of = None
            dup_status = "partial_media_reuse"
            is_indep = True
            reused_desc = ", ".join(f"{mod} (matches {oid})" for mod, oid in sorted(reused_media.items()))
            result.warnings.append(f"Partial media reuse detected for {reused_desc}.")
        elif near_dup is not None:
            is_dup = False
            dup_of = None
            dup_status = "near_duplicate_warning"
            is_indep = True
            result.warnings.append(
                f"Near-duplicate visual match (pHash distance {near_dup['hamming_distance']}) to {near_dup['matching_observation_id']}; review advised."
            )
        else:
            is_dup = False
            dup_of = None
            dup_status = "unique"
            is_indep = True

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        modality_label = (
            "multimodal" if (img_upload is not None and aud_upload is not None) else ("image" if img_upload else "audio")
        )
        try:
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
                image_sha256=img_sha,
                audio_sha256=aud_sha,
                image_phash=img_phash,
                evidence_fingerprint=fingerprint,
                is_duplicate=is_dup,
                duplicate_of_observation_id=dup_of,
                duplication_status=dup_status,
                is_independent_evidence=is_indep,
            )
        except IntegrityError:
            db.rollback()
            raced_obs, raced_payload = find_exact_duplicate_observation(
                db, session_id=session_id, evidence_fingerprint=fingerprint
            )
            if raced_obs is not None and fingerprint is not None:
                return ApiResponse(
                    request_id=request.state.request_id,
                    session_id=session_id,
                    data=_duplicate_response_payload(raced_obs, raced_payload, fingerprint),
                )
            raise

    payload = result.model_dump(
        exclude={"image_evidence": {"embedding"}, "audio_evidence": {"embedding"}}
    )
    payload["location_name"] = location_name
    payload["observation_timestamp"] = observation_timestamp
    payload["user_notes"] = user_notes
    payload["processing_time_ms"] = elapsed_ms
    payload["top_three_candidates"] = payload.get("top3_per_modality")
    payload["duplicate_detected"] = is_dup
    payload["duplication_status"] = dup_status
    payload["is_duplicate"] = is_dup
    payload["is_independent_evidence"] = is_indep
    payload["duplicate_of_observation_id"] = dup_of
    payload["evidence_fingerprint"] = fingerprint
    payload["image_sha256"] = img_sha
    payload["audio_sha256"] = aud_sha
    if reused_media:
        payload["reused_modalities"] = reused_media
    if near_dup is not None:
        payload["near_duplicate_warning"] = near_dup
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=payload,
    )
