# ECHOES Backend — Hugging Face Docker Space Image (CPU Inference + HF Hub Artifact Bootstrap)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ECHOES_ENV=production \
    ECHOES_DEVICE=cpu \
    ECHOES_PROJECT_ROOT=/app \
    ECHOES_PRELOAD_MODELS=true \
    ECHOES_VERIFY_ARTIFACT_HASHES=true \
    ECHOES_CORS_ORIGINS="" \
    ECHOES_EXPLANATION_PROVIDER=deterministic \
    PORT=7860 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# System libraries for soundfile (WAV/OGG/FLAC/MP3) and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements-backend.txt /app/requirements-backend.txt
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0 \
    && pip install -r /app/requirements-backend.txt

# Copy standalone backend, runtime echoes package, configs, manifest, and sanitised metrics
COPY src/echoes /app/src/echoes
COPY backend /app/backend
COPY scripts/download_model_artifacts.py /app/scripts/download_model_artifacts.py
COPY configs /app/configs
COPY models /app/models
COPY datasets /app/datasets
COPY reports /app/reports

# Ensure writable directories for SQLite DB and Hub-downloaded weights/prototypes under appuser
RUN mkdir -p /app/data \
    /app/models/trained/image_baseline \
    /app/models/trained/audio_baseline \
    /app/models/open_set \
    /app/models/calibrated \
    /app/datasets/processed \
    /app/datasets/metadata \
    && chown -R appuser:appuser /app

USER appuser
ENV PYTHONPATH=/app:/app/src

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/api/health || exit 1

# Single Uvicorn worker keeps RAM well inside HF Space CPU limits and loads models once
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
