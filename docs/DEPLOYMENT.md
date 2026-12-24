# ECHOES Backend Cloud Deployment Guide (Docker & Hugging Face Spaces)

## 1. Architecture & Runtime Footprint
The ECHOES FastAPI backend serves closed-set classification, calibrated open-set detection, quality-aware multimodal fusion, GBIF ecological lookup, session-scoped unfamiliar clustering, SQLite persistence, and downloadable PDF investigation reports.

- **Default Port:** `7860` (standard Hugging Face Spaces Docker port; configurable via `PORT` or `BACKEND_PORT`).
- **Compute Device:** CPU-compatible PyTorch (`ECHOES_DEVICE=cpu` in `Dockerfile`), GPU locally (`ECHOES_DEVICE=auto`).
- **Worker Topology:** Single Uvicorn worker (`--workers 1`) loads both checkpoints once at startup (~31.34 MB checkpoints + prototypes, <2 GB container RAM).
- **Non-Root Security:** Runs strictly as `appuser` (`uid 1000`). No root privileges, no absolute `D:\` Windows paths, zero training datasets bundled.

---

## 2. Required Runtime Artifacts (`33.23 MB` total)
Verified automatically on startup via [models/artifact_manifest.json](file:///d:/ooty%20hacks/models/artifact_manifest.json) and `backend/app/artifacts.py`:
- `models/trained/image_baseline/best_model.pt` (`16.38 MB`), `class_mapping.json`, `model_config.yaml`
- `models/trained/audio_baseline/best_model.pt` (`16.38 MB`), `class_mapping.json`, `model_config.yaml`
- `models/open_set/image_prototypes.npz` (`52 KB`), `audio_prototypes.npz` (`52 KB`)
- `models/calibrated/calibration_config.json`, `configs/open_set_thresholds.json`, `configs/species.yaml`, `configs/config.yaml`
- `datasets/processed/audio_normalization_stats.json`
- `datasets/metadata/known_ecological_profiles.json` (`340 KB`)

### Slim Container Option (Hugging Face Hub Bootstrap)
If deploying without baking `.pt` weights into the Git/Space repository (used by `deployment/huggingface-space/`):
1. Upload the 14 runtime artifacts to a Hugging Face model repository via `scripts/upload_model_artifacts.py`.
2. Set `ECHOES_HF_MODEL_REPO=<org>/<repo>` and pin `ECHOES_HF_MODEL_REVISION=<commit_sha>` (never unpinned `main` in strict production).
3. `backend/app/artifacts.py` downloads missing artifacts safely at startup and verifies every file against SHA-256 checksums in `models/artifact_manifest.json`.

### Cloud Deployment Packages (Phase 11A)
- **Backend Space Package:** `deployment/huggingface-space/` (standalone Docker Space package excluding training datasets, local DBs, and `.pt`/`.npz` binaries fetched via Hub).
- **Frontend Vercel Package:** `frontend/` with `frontend/vercel.json` (SPA rewrites + immutable asset cache) and `VITE_API_BASE_URL` pointing to the deployed Hugging Face Space URL.

---

## 3. Database Persistence Caveat & PostgreSQL Migration
- **Local / Ephemeral SQLite Default:** `ECHOES_DATABASE_URL` defaults to `sqlite:///./data/echoes.db` (WAL mode, `PRAGMA foreign_keys=ON`).
- **Ephemeral Cloud Storage Warning:** On Hugging Face Spaces free/ephemeral Docker instances, container restarts wipe `/app/data/echoes.db`. Uploaded audio/image files are **never retained** permanently (always processed inside temporary directories and deleted immediately).
- **Zero-Code Neon PostgreSQL Migration:** Attach a Neon PostgreSQL database and set `ECHOES_DATABASE_URL`:
  ```bash
  ECHOES_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST/neondb?sslmode=require&channel_binding=require
  ```
  `postgres://` / `postgresql://` schemes automatically normalize to `postgresql+psycopg://` (`psycopg[binary]`), SSL security parameters (`sslmode=require`) are preserved/enforced, and lightweight pooling (`pool_size=3`, `max_overflow=2`, `pool_recycle=300`, `pool_pre_ping=True`, `connect_timeout=10`) handles serverless auto-suspend wakeups cleanly. If `ECHOES_DATABASE_URL` is configured and unreachable, startup fails fast instead of silently falling back to SQLite. SQLAlchemy ORM schemas initialize non-destructively via `Base.metadata.create_all`.

---

## 4. Local Docker Build & Run Commands
```bash
# Build CPU-ready image
docker build -t echoes-backend:latest .

# Run locally on port 7860
docker run --rm -p 7860:7860 \
  -e ECHOES_CORS_ORIGINS="http://localhost:5173" \
  echoes-backend:latest
```

---

## 5. Adaption AI Provider Readiness
Keep `ECHOES_EXPLANATION_PROVIDER=deterministic` until the Adaption AI fine-tuned reasoning endpoint is deployed. To connect later without modifying backend routes:
```bash
ECHOES_EXPLANATION_PROVIDER=adaption_ai
ADAPTION_API_BASE_URL=https://your-deployed-inference-endpoint
ADAPTION_API_KEY=<secret>
ADAPTION_MODEL_ID=<model-id>
```
If the endpoint is unreachable or credentials are unset, the service automatically preserves the deterministic evidence explainer fallback.
