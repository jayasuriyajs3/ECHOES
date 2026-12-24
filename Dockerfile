# ECHOES Backend Inference & Hugging Face Spaces Deployment Image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ECHOES_ENV=production \
    ECHOES_DEVICE=cpu \
    ECHOES_PROJECT_ROOT=/app \
    PORT=7860 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# System libraries for soundfile (OGG/WAV/FLAC/MP3) and Pillow image codecs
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

# Copy runtime application code and required lightweight configs/artifacts only
COPY src/echoes /app/src/echoes
COPY backend /app/backend
COPY scripts/download_model_artifacts.py /app/scripts/download_model_artifacts.py
COPY configs/config.yaml configs/species.yaml configs/open_set_thresholds.json /app/configs/
COPY models/artifact_manifest.json /app/models/artifact_manifest.json
COPY models/trained/image_baseline /app/models/trained/image_baseline
COPY models/trained/audio_baseline /app/models/trained/audio_baseline
COPY models/open_set /app/models/open_set
COPY models/calibrated/calibration_config.json /app/models/calibrated/calibration_config.json
COPY datasets/processed/audio_normalization_stats.json /app/datasets/processed/audio_normalization_stats.json
COPY datasets/metadata/known_ecological_profiles.json /app/datasets/metadata/known_ecological_profiles.json

# Writable directory for SQLite DB inside non-root container (ephemeral on HF free tier)
RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser
ENV PYTHONPATH=/app:/app/src

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/api/health || exit 1

# Single inference worker to stay within CPU RAM limits on Spaces
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
