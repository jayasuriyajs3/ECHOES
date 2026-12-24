"""ECHOES production FastAPI application entrypoint."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import gc
import logging
from pathlib import Path
import sys
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.artifacts import ensure_and_verify_artifacts
from backend.app.config import BackendSettings, get_settings
from backend.app.db.database import DatabaseManager
from backend.app.deps import SlidingWindowRateLimiter
from backend.app.providers.explanation import build_explanation_provider
from backend.app.routers import dashboard, ghost_population, inference, observations, system
from backend.app.schemas import ErrorDetail, ErrorResponse

LOGGER = logging.getLogger("echoes.backend")


def create_app(settings_override: BackendSettings | None = None) -> FastAPI:
    """Create configured FastAPI app instance with startup preloading & DB initialization."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.rate_limiter = SlidingWindowRateLimiter(max_per_minute=settings.rate_limit_per_minute)
        app.state.inference_semaphore = asyncio.Semaphore(max(1, settings.max_concurrent_inference))

        # 1. Initialize SQLite / SQLAlchemy database
        db_mgr = DatabaseManager(settings.resolved_database_url)
        db_mgr.init_db()
        app.state.db_manager = db_mgr

        # 2. Verify runtime model & prototype artifacts (bootstrap from HF Hub if configured & missing)
        artifact_status = ensure_and_verify_artifacts(settings)
        app.state.artifact_status = artifact_status

        # 3. Load inference service once at startup (ONNX Runtime or PyTorch)
        explainer = build_explanation_provider(settings)
        runtime_kind = settings.resolved_inference_runtime
        app.state.inference_runtime = runtime_kind
        if runtime_kind == "onnx":
            from echoes.investigation.onnx_service import EchoesOnnxPipelineService

            svc = EchoesOnnxPipelineService(
                project_root=settings.project_root,
                device="cpu",
                explainer=explainer,
                num_threads=settings.onnx_num_threads,
            )
        else:
            from echoes.investigation.service import EchoesPipelineService

            svc = EchoesPipelineService(
                project_root=settings.project_root,
                device=settings.device,
                explainer=explainer,
            )
        if settings.preload_models_on_startup:
            svc._get_image_model()
            svc._get_audio_model()
            gc.collect()
        app.state.echoes_service = svc

        LOGGER.info(
            "ECHOES Backend initialized | runtime=%s | device=%s | db=%s (%s) | explainer=%s",
            runtime_kind,
            svc.device,
            db_mgr.backend_name,
            db_mgr.redacted_target,
            svc.explainer.provider_name,
        )
        yield
        db_mgr.engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Multimodal Biodiversity Discovery and Investigation API for Ooty Hacks 2026 "
            "(Mission 02: Beyond the Canopy). Supports Western Ghats bird classification, open-set "
            "detection, ecological plausibility checks, quality-aware fusion, unfamiliar clustering, "
            "session-scoped SQLite storage, and PDF reporting."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Echoes-Session", "X-Request-ID", "Content-Disposition"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")
        code = f"HTTP_{exc.status_code}"
        err = ErrorResponse(
            request_id=req_id,
            error=ErrorDetail(code=code, message=str(exc.detail)),
        )
        return JSONResponse(status_code=exc.status_code, content=err.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")
        err = ErrorResponse(
            request_id=req_id,
            error=ErrorDetail(
                code="VALIDATION_ERROR",
                message="Invalid request parameters or payload.",
                details=exc.errors(),
            ),
        )
        return JSONResponse(status_code=422, content=err.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")
        LOGGER.exception("Unhandled error [%s]: %s", req_id, exc)
        err = ErrorResponse(
            request_id=req_id,
            error=ErrorDetail(code="INTERNAL_SERVER_ERROR", message="An unexpected server error occurred."),
        )
        return JSONResponse(status_code=500, content=err.model_dump())

    app.include_router(system.router)
    app.include_router(inference.router)
    app.include_router(observations.router)
    app.include_router(dashboard.router)
    app.include_router(ghost_population.router)
    return app


app = create_app()
