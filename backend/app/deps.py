"""FastAPI dependencies for session scoping, DB sessions, rate limiting, and inference guards."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Generator
import threading
import time
from typing import TYPE_CHECKING, Any
import uuid

from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from backend.app.config import BackendSettings

if TYPE_CHECKING:
    from echoes.investigation.onnx_service import EchoesOnnxPipelineService
    from echoes.investigation.service import EchoesPipelineService


SESSION_HEADER = "X-Echoes-Session"
SESSION_COOKIE = "echoes_session_id"


def get_settings_dep(request: Request) -> BackendSettings:
    return request.app.state.settings


def get_db(request: Request) -> Generator[Session, None, None]:
    yield from request.app.state.db_manager.session()


def get_pipeline_service(request: Request) -> "EchoesPipelineService | EchoesOnnxPipelineService":
    svc = getattr(request.app.state, "echoes_service", None)
    if svc is None:
        raise HTTPException(status_code=503, detail="Model inference service is still initializing.")
    return svc


def resolve_session_id(request: Request, response: Response) -> str:
    """Resolve explicit session header or cookie; isolate anonymous calls in ephemeral sessions."""
    sid = request.headers.get(SESSION_HEADER) or request.cookies.get(SESSION_COOKIE)
    if not sid or not sid.strip():
        sid = f"anon_{uuid.uuid4().hex}"
    else:
        sid = sid.strip()[:120]
    request.state.session_id = sid
    response.headers[SESSION_HEADER] = sid
    response.set_cookie(key=SESSION_COOKIE, value=sid, httponly=True, samesite="lax")
    return sid


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by session or client IP."""

    def __init__(self, max_per_minute: int = 60) -> None:
        self.max_per_minute = max(1, int(max_per_minute))
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_per_minute:
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({self.max_per_minute} requests/minute). Please retry shortly.",
                )
            q.append(now)


def enforce_rate_limit(request: Request, session_id: str = Depends(resolve_session_id)) -> str:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_host = request.client.host if request.client else "unknown"
    limiter.check(f"{session_id}:{client_host}")
    return session_id


def get_inference_semaphore(request: Request) -> asyncio.Semaphore:
    return request.app.state.inference_semaphore
