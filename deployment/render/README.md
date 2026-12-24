# ECHOES Backend — Render Free Web Service Deployment

Standalone ONNX Runtime CPU deployment package engineered for **Render Free** (`512 MB RAM`, `0.1 CPU`, ephemeral filesystem).

## Architecture Highlights
- **Inference Runtime:** `onnxruntime` CPU (`ECHOES_INFERENCE_RUNTIME=onnx`, zero PyTorch/torchvision/pandas/scikit-learn in container)
- **Peak Memory Profile:** `~259 MB` peak RSS under repeated multimodal investigations (`~224 MB` steady RSS), leaving ~250 MB headroom inside Render's 512 MB cap
- **Dynamic Port:** Binds `0.0.0.0:${PORT}` (`render.yaml` + Render runtime `PORT`) with `--workers 1`
- **Health & Readiness:** `GET /api/health` (Render health check path), `GET /api/ready`
- **Artifact Bootstrap:** Downloads `models/onnx/image_model.onnx`, `models/onnx/audio_segment_model.onnx`, and prototypes from `ECHOES_HF_MODEL_REPO` at `ECHOES_HF_MODEL_REVISION` and verifies every file against SHA-256 checksums in `models/artifact_manifest_onnx.json`

## Required Render Environment Variables
Set in **Render Dashboard → Environment** (secret values have `sync: false` in `render.yaml`):
- `HF_TOKEN`: Read-only Hugging Face token (`HF_READ_TOKEN` value) for private `suriyajs03/echoes-wildlife-models`
- `ECHOES_HF_MODEL_REPO`: `suriyajs03/echoes-wildlife-models`
- `ECHOES_HF_MODEL_REVISION`: Versioned ONNX branch/commit SHA (e.g., `onnx-v1` or pinned commit OID)
- `ECHOES_CORS_ORIGINS`: Allowed frontend origin(s), e.g. `https://<app>.vercel.app` (or `http://127.0.0.1:5173` during initial integration testing)
- `ECHOES_DATABASE_URL`: Neon PostgreSQL connection string (`postgresql://...` or `postgresql+psycopg://...?sslmode=require&channel_binding=require`). Uses lightweight pooling (`pool_size=3`, `max_overflow=2`, `pool_recycle=300`, `pool_pre_ping=True`, `connect_timeout=10`) tailored for Render Free `512 MB RAM` and fails fast if misconfigured (only falls back to ephemeral SQLite `/app/data/echoes.db` when unset).
