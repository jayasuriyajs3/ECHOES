"""Lightweight read-only FastAPI router for The Ghost Population bonus challenge dashboard."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response

from backend.app.config import BackendSettings
from backend.app.deps import get_settings_dep, resolve_session_id
from backend.app.schemas import ApiResponse
from backend.app.services.ghost_reporting import build_ghost_pdf_bytes

router = APIRouter(prefix="/api/ghost", tags=["ghost_population"])


@lru_cache(maxsize=2)
def _load_payload(payload_path_str: str) -> dict[str, Any]:
    p = Path(payload_path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Sanitized Ghost Population payload missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _get_payload(settings: BackendSettings) -> dict[str, Any]:
    candidates = [
        settings.project_root / "reports" / "ghost_population" / "frontend_payload.json",
        Path(__file__).resolve().parents[3] / "reports" / "ghost_population" / "frontend_payload.json",
    ]
    for path in candidates:
        if path.is_file():
            return _load_payload(str(path))
    raise HTTPException(
        status_code=503,
        detail="Ghost Population sanitized summary data is not available on this deployment.",
    )


@router.get("/summary", response_model=ApiResponse[dict])
def ghost_summary(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return high-level Ghost Population KPIs and data quality cleanup statistics."""
    payload = _get_payload(settings)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "mission": payload["mission"],
            "subtitle": payload["subtitle"],
            "event_label": payload["event_label"],
            "summary": payload["summary"],
            "data_quality": payload["data_quality"],
            "methodology_steps": payload["methodology_steps"],
        },
    )


@router.get("/regional-trends", response_model=ApiResponse[dict])
def ghost_regional_trends(
    request: Request,
    region: str | None = Query(default=None, description="Optional region filter: CENTRAL, NORTH, SOUTH"),
    settings: BackendSettings = Depends(get_settings_dep),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return wave W0-W3 raw detection vs calibrated occupancy estimates across CAL and BLIND."""
    payload = _get_payload(settings)
    trends = payload["regional_trends"]
    if region:
        reg = region.strip().upper()
        if reg not in {"CENTRAL", "NORTH", "SOUTH"}:
            raise HTTPException(status_code=422, detail="Region must be CENTRAL, NORTH, or SOUTH.")
        return ApiResponse(
            request_id=request.state.request_id,
            session_id=session_id,
            data={
                "CAL": {reg: trends["CAL"][reg]},
                "BLIND": {reg: trends["BLIND"][reg]},
                "note": trends["note"],
            },
        )
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=trends,
    )


@router.get("/model-comparison", response_model=ApiResponse[dict])
def ghost_model_comparison(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return 5-fold CAL site-grouped validation metrics across all benchmarked models."""
    payload = _get_payload(settings)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=payload["model_comparison"],
    )


@router.get("/species", response_model=ApiResponse[dict])
def ghost_species_risk(
    request: Request,
    partition: str = Query(default="CAL", description="CAL or BLIND"),
    region: str = Query(default="ALL", description="ALL, CENTRAL, NORTH, or SOUTH"),
    settings: BackendSettings = Depends(get_settings_dep),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return verified SP01-SP10 occupancy trajectory, uncertainty, and disappearance risk."""
    part = partition.strip().upper()
    reg = region.strip().upper()
    if part not in {"CAL", "BLIND"}:
        raise HTTPException(status_code=422, detail="Partition must be CAL or BLIND.")
    if reg not in {"ALL", "CENTRAL", "NORTH", "SOUTH"}:
        raise HTTPException(status_code=422, detail="Region must be ALL, CENTRAL, NORTH, or SOUTH.")
    payload = _get_payload(settings)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={
            "partition": part,
            "region": reg,
            "species": payload["species_risk"][part][reg],
        },
    )


@router.get("/audit-plan", response_model=ApiResponse[dict])
def ghost_audit_plan(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return precomputed optimal 30-unit MILP field-verification allocation and priority metrics."""
    payload = _get_payload(settings)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data=payload["audit_plan"],
    )


@router.get("/insights", response_model=ApiResponse[dict])
def ghost_insights(
    request: Request,
    settings: BackendSettings = Depends(get_settings_dep),
    session_id: str = Depends(resolve_session_id),
) -> ApiResponse[dict]:
    """Return regional ecological insights reconciling NORTH, SOUTH, and CENTRAL findings."""
    payload = _get_payload(settings)
    return ApiResponse(
        request_id=request.state.request_id,
        session_id=session_id,
        data={"insights": payload["insights"]},
    )


@router.get("/report")
def ghost_pdf_report(
    settings: BackendSettings = Depends(get_settings_dep),
) -> Response:
    """Generate and stream the downloadable A4 Ghost Population scientific PDF report."""
    payload = _get_payload(settings)
    pdf_bytes = build_ghost_pdf_bytes(payload)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="echoes_ghost_population_scientific_report.pdf"',
            "Cache-Control": "no-store",
        },
    )
