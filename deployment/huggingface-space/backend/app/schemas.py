"""Consistent FastAPI response & error envelope schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ApiResponse(BaseModel, Generic[T]):
    """Consistent success wrapper returned by every JSON endpoint."""

    success: bool = True
    request_id: str
    timestamp: str = Field(default_factory=utc_iso)
    session_id: str | None = None
    data: T


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Consistent error envelope returned on validation, auth, rate-limit, and server errors."""

    success: bool = False
    request_id: str
    timestamp: str = Field(default_factory=utc_iso)
    error: ErrorDetail


class PaginatedObservations(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[dict[str, Any]]
