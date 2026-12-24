# ECHOES Backend — Render Free Web Service Image (512 MB RAM, ONNX Runtime CPU)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ECHOES_ENV=production \
    ECHOES_INFERENCE_RUNTIME=onnx \
    ECHOES_DEVICE=cpu \
    ECHOES_PROJECT_ROOT=/app \
    ECHOES_ONNX_NUM_THREADS=1 \
    ECHOES_MAX_CONCURRENT_INFERENCE=1 \
    ECHOES_PRELOAD_MODELS=true \
    ECHOES_VERIFY_ARTIFACT_HASHES=true \
    ECHOES_CORS_ORIGINS="" \
    ECHOES_EXPLANATION_PROVIDER=deterministic \
    HF_HOME=/app/.hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000

# System library for soundfile decoding (WAV/OGG/MP3) + curl for health probes
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root runtime user
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements-render.txt /app/requirements-render.txt
RUN pip install --upgrade pip \
    && pip install -r /app/requirements-render.txt

# Copy standalone ONNX-capable backend, runtime echoes modules, configs, and sanitised metrics
COPY src/echoes /app/src/echoes
COPY backend /app/backend
COPY scripts/download_model_artifacts.py /app/scripts/download_model_artifacts.py
COPY configs /app/configs
COPY models /app/models
COPY datasets /app/datasets
COPY reports /app/reports

# Writable paths for ephemeral SQLite DB, HF cache, and Hub-downloaded ONNX/prototype artifacts
RUN mkdir -p /app/data \
    /app/.hf_cache \
    /app/models/onnx \
    /app/models/open_set \
    /app/models/trained/image_baseline \
    /app/models/trained/audio_baseline \
    /app/models/calibrated \
    /app/datasets/processed \
    /app/datasets/metadata \
    && chown -R appuser:appuser /app

USER appuser
ENV PYTHONPATH=/app:/app/src

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT:-10000}/api/health || exit 1

# Single Uvicorn worker strictly within Render Free 512 MB RAM budget
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
