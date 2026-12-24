"""Session-scoped observation history, unfamiliar clusters, alerts & PDF reports endpoints."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.app.db.models import AlertRecord, UnfamiliarClusterRecord
from backend.app.db.repository import (
    delete_observation,
    get_observation_detail,
    list_observations,
)
from backend.app.deps import enforce_rate_limit, get_db, resolve_session_id
from backend.app.schemas import ApiResponse
from backend.app.services.reporting import generate_investigation_pdf

router = APIRouter(prefix="/api", tags=["Observations, Alerts & Reports"])


@router.get("/observations", response_model=ApiResponse[dict])
def get_observations_endpoint(
    request: Request,
    assessment: str | None = Query(default=None),
    species: str | None = Query(default=None),
    modality: str | None = Query(default=None),
    priority: str | None = Query(default=None),
    sort_by: Literal["created_at", "confidence", "assessment", "priority", "processing_time_ms"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """List session-scoped observations with filtering, sorting and pagination."""
    rows, total = list_observations(
        db,
        session_id=session_id,
        assessment=assessment,
        species=species,
        modality=modality,
        priority=priority,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
        offset=offset,
    )
    items = [
        {
            "observation_id": r.id,
            "created_at": r.created_at.isoformat(),
            "modality": r.modality,
            "image_filename": r.image_filename,
            "audio_filename": r.audio_filename,
            "location_name": r.location_name,
            "observation_timestamp": r.observation_timestamp,
            "assessment": r.assessment,
            "candidate_species": r.candidate_species,
            "common_name": r.common_name,
            "scientific_name": r.scientific_name,
            "confidence": r.confidence,
            "evidence_agreement": r.evidence_agreement,
            "investigation_priority": r.investigation_priority,
            "recommended_action": r.recommended_action,
            "processing_time_ms": r.processing_time_ms,
            "duplication_status": getattr(r, "duplication_status", "unverified"),
            "is_duplicate": bool(getattr(r, "is_duplicate", False)),
            "is_independent_evidence": bool(getattr(r, "is_independent_evidence", True)),
            "duplicate_of_observation_id": getattr(r, "duplicate_of_observation_id", None),
        }
        for r in rows
    ]
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={"total": total, "limit": limit, "offset": offset, "items": items},
    )


@router.get("/observations/{observation_id}", response_model=ApiResponse[dict])
def get_observation_detail_endpoint(
    observation_id: str,
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """Retrieve full investigation result strictly for the owning demonstration session."""
    obs, payload = get_observation_detail(db, session_id=session_id, observation_id=observation_id)
    if obs is None or payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"Observation {observation_id!r} not found in current session.",
        )
    payload["created_at"] = obs.created_at.isoformat()
    payload["latitude"] = obs.latitude
    payload["longitude"] = obs.longitude
    payload["location_name"] = obs.location_name
    payload["observation_timestamp"] = obs.observation_timestamp
    payload["user_notes"] = obs.user_notes
    payload["processing_time_ms"] = obs.processing_time_ms
    payload["duplication_status"] = getattr(obs, "duplication_status", "unverified")
    payload["is_duplicate"] = bool(getattr(obs, "is_duplicate", False))
    payload["is_independent_evidence"] = bool(getattr(obs, "is_independent_evidence", True))
    payload["duplicate_of_observation_id"] = getattr(obs, "duplicate_of_observation_id", None)
    payload["evidence_fingerprint"] = getattr(obs, "evidence_fingerprint", None)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=payload,
    )


@router.delete("/observations/{observation_id}", response_model=ApiResponse[dict])
def delete_observation_endpoint(
    observation_id: str,
    request: Request,
    session_id: str = Depends(enforce_rate_limit),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """Delete an observation strictly inside the owning session."""
    deleted = delete_observation(db, session_id=session_id, observation_id=observation_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Observation {observation_id!r} not found in current session.",
        )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={"deleted": True, "observation_id": observation_id},
    )


@router.get("/unfamiliar/clusters", response_model=ApiResponse[dict])
def get_unfamiliar_clusters_endpoint(
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """Return session-scoped clustering of POTENTIALLY_UNFAMILIAR observations."""
    rows = list(
        db.scalars(
            select(UnfamiliarClusterRecord)
            .where(UnfamiliarClusterRecord.session_id == session_id)
            .order_by(desc(UnfamiliarClusterRecord.num_related_observations))
        ).all()
    )
    clusters = [
        {
            "cluster_id": c.cluster_id,
            "modality": c.modality,
            "num_related_observations": c.num_related_observations,
            "is_recurring_group": c.is_recurring_group,
            "mean_cosine_similarity": c.mean_cosine_similarity,
            "min_pairwise_cosine_similarity": c.min_pairwise_cosine_similarity,
            "representative_observation_id": c.representative_observation_id,
            "observation_ids": json.loads(c.observation_ids_json),
            "timestamps": json.loads(c.timestamps_json),
            "similarity_evidence": c.similarity_evidence,
            "investigation_recommendation": c.investigation_recommendation,
        }
        for c in rows
    ]
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "total_clusters": len(clusters),
            "recurring_clusters": sum(1 for c in clusters if c["is_recurring_group"]),
            "clusters": clusters,
        },
    )


@router.get("/alerts", response_model=ApiResponse[dict])
def get_alerts_endpoint(
    request: Request,
    priority: str | None = Query(default=None),
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """List session-scoped HIGH/CRITICAL wildlife investigation alerts."""
    stmt = select(AlertRecord).where(AlertRecord.session_id == session_id)
    if priority:
        stmt = stmt.where(AlertRecord.priority == priority)
    stmt = stmt.order_by(desc(AlertRecord.created_at))
    rows = list(db.scalars(stmt).all())
    items = [
        {
            "alert_id": a.id,
            "observation_id": a.observation_id,
            "priority": a.priority,
            "assessment": a.assessment,
            "candidate_species": a.candidate_species,
            "title": a.title,
            "message": a.message,
            "is_acknowledged": a.is_acknowledged,
            "created_at": a.created_at.isoformat(),
        }
        for a in rows
    ]
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={"total_alerts": len(items), "alerts": items},
    )


@router.get("/reports/{observation_id}", response_model=ApiResponse[dict])
def get_report_metadata_endpoint(
    observation_id: str,
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    """Return structured JSON investigation report payload for an owning session observation."""
    obs, payload = get_observation_detail(db, session_id=session_id, observation_id=observation_id)
    if obs is None or payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"Report for observation {observation_id!r} not found in current session.",
        )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "observation_id": obs.id,
            "created_at": obs.created_at.isoformat(),
            "location_name": obs.location_name,
            "observation_timestamp": obs.observation_timestamp,
            "user_notes": obs.user_notes,
            "download_url": f"/api/reports/{obs.id}/download",
            "report": payload,
        },
    )


@router.get("/reports/{observation_id}/download")
def download_report_pdf_endpoint(
    observation_id: str,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> Response:
    """Generate and stream downloadable PDF investigation report for an owning session observation."""
    obs, payload = get_observation_detail(db, session_id=session_id, observation_id=observation_id)
    if obs is None or payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"Report for observation {observation_id!r} not found in current session.",
        )
    pdf_bytes = generate_investigation_pdf(
        payload,
        location_name=obs.location_name,
        observation_timestamp=obs.observation_timestamp,
        user_notes=obs.user_notes,
        created_at_iso=obs.created_at.isoformat(),
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="echoes_report_{obs.id}.pdf"',
            "Cache-Control": "no-store",
        },
    )
