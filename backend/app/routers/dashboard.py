"""Database-driven dashboard analytics endpoints (session-scoped, honest empty states)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from backend.app.db.repository import (
    compute_assessment_distribution,
    compute_daily_timeline,
    compute_dashboard_summary,
    compute_priority_distribution,
    compute_species_distribution,
    compute_unfamiliar_reference_distribution,
)
from backend.app.deps import get_db, resolve_session_id
from backend.app.schemas import ApiResponse

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard Analytics"])


@router.get("/summary", response_model=ApiResponse[dict])
def dashboard_summary(
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=compute_dashboard_summary(db, session_id=session_id),
    )


@router.get("/species-distribution", response_model=ApiResponse[dict])
def dashboard_species_distribution(
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    items = compute_species_distribution(db, session_id=session_id)
    unfam_refs = compute_unfamiliar_reference_distribution(db, session_id=session_id)
    priorities = compute_priority_distribution(db, session_id=session_id)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "species": items,
            "unfamiliar_references": unfam_refs,
            "priority_distribution": priorities,
        },
    )


@router.get("/assessment-distribution", response_model=ApiResponse[dict])
def dashboard_assessment_distribution(
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    items = compute_assessment_distribution(db, session_id=session_id)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={"assessments": items},
    )


@router.get("/timeline", response_model=ApiResponse[dict])
def dashboard_timeline(
    request: Request,
    session_id: str = Depends(resolve_session_id),
    db: Session = Depends(get_db),
) -> ApiResponse[dict]:
    items = compute_daily_timeline(db, session_id=session_id)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={"timeline": items},
    )
