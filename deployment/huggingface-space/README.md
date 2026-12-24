---
title: ECHOES Wildlife Intelligence API
emoji: 🦜
colorFrom: green
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ECHOES — Multimodal Biodiversity Discovery API

Standalone FastAPI inference backend for **ECHOES** (*Ooty Hacks 2026 — Mission 02: Beyond the Canopy*).

## Runtime Architecture
- **Port:** `7860` (`GET /api/health`, `GET /api/ready`, `GET /docs`)
- **Inference Device:** CPU PyTorch (`ECHOES_DEVICE=cpu`), single Uvicorn worker (`--workers 1`)
- **Model Bootstrap:** Downloads missing runtime checkpoints/prototypes from `ECHOES_HF_MODEL_REPO` (pinned `ECHOES_HF_MODEL_REVISION`) on startup and verifies all 14 artifacts against SHA-256 checksums in `models/artifact_manifest.json`.
- **Persistence:** SQLite by default (`/app/data/echoes.db`, ephemeral across Space restarts) or external PostgreSQL via `ECHOES_DATABASE_URL`. Uploaded media is decoded inside ephemeral per-request temp directories and deleted immediately.

## Required Space Variables & Secrets
Set these in **Space Settings → Variables and secrets**:
- `ECHOES_HF_MODEL_REPO` (Variable): `<owner>/<model-repo>` containing the 14 runtime artifacts uploaded via `scripts/upload_model_artifacts.py`
- `ECHOES_HF_MODEL_REVISION` (Variable): Pinned commit SHA (recommended) or branch name (default `main`)
- `ECHOES_CORS_ORIGINS` (Variable): Comma-separated Vercel frontend origin(s), e.g. `https://echoes.vercel.app`
- `HF_TOKEN` (Secret, optional): Required only if `ECHOES_HF_MODEL_REPO` is private
- `ECHOES_DATABASE_URL` (Secret, optional): External PostgreSQL connection string for persistent storage
