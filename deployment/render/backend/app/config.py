"""Environment-driven configuration for ECHOES FastAPI backend (SQLite/PostgreSQL & Cloud ready)."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ROOT_DOTENV = DEFAULT_PROJECT_ROOT / ".env"
if _ROOT_DOTENV.is_file():
    load_dotenv(_ROOT_DOTENV, override=False)


class BackendSettings(BaseModel):
    """Runtime settings sourced cleanly from environment variables (zero hardcoded local drives)."""

    app_name: str = "ECHOES Wildlife Intelligence API"
    app_version: str = "1.0.0"
    env: str = Field(default_factory=lambda: os.getenv("ECHOES_ENV", "development"))
    project_root: Path = Field(
        default_factory=lambda: Path(os.getenv("ECHOES_PROJECT_ROOT", str(DEFAULT_PROJECT_ROOT))).resolve()
    )
    host: str = Field(default_factory=lambda: os.getenv("BACKEND_HOST", os.getenv("ECHOES_HOST", "0.0.0.0")))
    port: int = Field(default_factory=lambda: int(os.getenv("PORT", os.getenv("BACKEND_PORT", "7860"))))
    device: str = Field(default_factory=lambda: os.getenv("ECHOES_DEVICE", "auto"))

    # Database URL (defaults to local SQLite relative to project_root; swap to postgresql+psycopg://... anytime)
    database_url: str | None = Field(default_factory=lambda: os.getenv("ECHOES_DATABASE_URL"))

    # CORS origins comma-separated list (no localhost fallback in production)
    cors_origins_raw: str = Field(
        default_factory=lambda: os.getenv(
            "ECHOES_CORS_ORIGINS",
            ""
            if os.getenv("ECHOES_ENV", "development").lower() == "production"
            else "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
        )
    )

    # Upload & validation bounds
    max_upload_bytes: int = Field(
        default_factory=lambda: int(float(os.getenv("ECHOES_MAX_UPLOAD_MB", "25")) * 1024 * 1024)
    )
    max_audio_duration_sec: float = Field(
        default_factory=lambda: float(os.getenv("ECHOES_MAX_AUDIO_SEC", "600.0"))
    )
    min_image_dim_px: int = Field(default_factory=lambda: int(os.getenv("ECHOES_MIN_IMAGE_DIM", "16")))
    max_image_dim_px: int = Field(default_factory=lambda: int(os.getenv("ECHOES_MAX_IMAGE_DIM", "12000")))

    # Rate limiting & concurrency guardrails
    rate_limit_per_minute: int = Field(default_factory=lambda: int(os.getenv("ECHOES_RATE_LIMIT_PER_MIN", "60")))
    max_concurrent_inference: int = Field(
        default_factory=lambda: int(os.getenv("ECHOES_MAX_CONCURRENT_INFERENCE", "2"))
    )

    # Explanation provider hook ("deterministic" | "adaption_local" | "adaption_ai")
    explanation_provider: Literal["deterministic", "adaption_local", "adaption_ai"] = Field(
        default_factory=lambda: (
            os.getenv("ECHOES_EXPLANATION_PROVIDER", "deterministic").strip().lower()
            if os.getenv("ECHOES_EXPLANATION_PROVIDER", "deterministic").strip().lower()
            in {"deterministic", "adaption_local", "adaption_ai"}
            else "deterministic"
        )
    )
    adaption_enabled: bool = Field(
        default_factory=lambda: os.getenv("ECHOES_ADAPTION_ENABLED", "false").lower() == "true"
    )
    adaption_api_base_url: str | None = Field(default_factory=lambda: os.getenv("ADAPTION_API_BASE_URL") or None)
    adaption_api_key: str | None = Field(default_factory=lambda: os.getenv("ADAPTION_API_KEY") or None)
    adaption_model_id: str | None = Field(default_factory=lambda: os.getenv("ADAPTION_MODEL_ID") or None)
    adaption_adapter_path: str = Field(
        default_factory=lambda: os.getenv("ADAPTION_ADAPTER_PATH", "models/trained/adaption/extracted")
    )
    adaption_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("ADAPTION_TIMEOUT_SECONDS", "15"))
    )

    # Inference runtime selection ("auto" | "pytorch" | "onnx")
    inference_runtime: Literal["auto", "pytorch", "onnx"] = Field(
        default_factory=lambda: (
            os.getenv("ECHOES_INFERENCE_RUNTIME", "auto").strip().lower()
            if os.getenv("ECHOES_INFERENCE_RUNTIME", "auto").strip().lower() in {"auto", "pytorch", "onnx"}
            else "auto"
        )
    )
    onnx_num_threads: int = Field(default_factory=lambda: int(os.getenv("ECHOES_ONNX_NUM_THREADS", "1")))

    # Hugging Face Hub deployment artifact bootstrap (optional for slim Docker images)
    hf_model_repo: str | None = Field(default_factory=lambda: os.getenv("ECHOES_HF_MODEL_REPO") or None)
    hf_model_revision: str = Field(default_factory=lambda: os.getenv("ECHOES_HF_MODEL_REVISION", "main"))
    artifact_manifest_relpath: str | None = Field(
        default_factory=lambda: os.getenv("ECHOES_ARTIFACT_MANIFEST") or None
    )
    verify_artifact_hashes: bool = Field(
        default_factory=lambda: os.getenv("ECHOES_VERIFY_ARTIFACT_HASHES", "true").lower() == "true"
    )
    preload_models_on_startup: bool = Field(
        default_factory=lambda: os.getenv("ECHOES_PRELOAD_MODELS", "true").lower() == "true"
    )

    @property
    def resolved_inference_runtime(self) -> Literal["pytorch", "onnx"]:
        if self.inference_runtime in {"pytorch", "onnx"}:
            return self.inference_runtime
        try:
            import torch  # noqa: F401

            return "pytorch"
        except ImportError:
            return "onnx"

    @property
    def resolved_artifact_manifest_path(self) -> Path:
        if self.artifact_manifest_relpath:
            p = Path(self.artifact_manifest_relpath)
            return p if p.is_absolute() else (self.project_root / p)
        if self.resolved_inference_runtime == "onnx":
            return self.project_root / "models" / "artifact_manifest_onnx.json"
        return self.project_root / "models" / "artifact_manifest.json"

    @property
    def resolved_database_url(self) -> str:
        from backend.app.db.database import normalize_database_url

        if self.database_url and self.database_url.strip():
            return normalize_database_url(self.database_url)
        db_path = (self.project_root / "data" / "echoes.db").resolve()
        return f"sqlite:///{db_path.as_posix()}"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    return BackendSettings()
