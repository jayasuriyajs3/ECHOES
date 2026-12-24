# Production Reliability & Render Free Runtime Architecture (Phase 13E)

**Frontend Target:** Vercel (`https://echoeswildlife.vercel.app/`)  
**Backend Target:** Render Free Web Service (`https://echoes-wildlife-api.onrender.com/`, 512 MB RAM, 0.1 CPU)  
**Database Target:** Neon PostgreSQL (`ECHOES_DATABASE_URL`) / Isolated SQLite for local dev & tests

---

## 1. Render Free Cold-Start Handling

Render Free spins down inactive containers, causing initial health/readiness probes to fail with network errors or `502/503` responses for 30–90+ seconds.

### Frontend State Machine ([api.ts](file:///d:/ooty%20hacks/frontend/src/lib/api.ts), [App.tsx](file:///d:/ooty%20hacks/frontend/src/App.tsx))
`waitForBackendReady` implements bounded exponential backoff with ±15% jitter (`[1.5s, 3s, 5s, 8s, 12s, 15s]`, default maximum window `110,000 ms`) across 6 explicit UI states:
1. `connecting`: Initial probe to `GET /api/health`.
2. `starting`: Non-200 or network unreachable while container wakes (displays factual elapsed seconds).
3. `verifying`: `GET /api/health` succeeded; polling `GET /api/ready` for model/DB readiness.
4. `ready`: Models loaded and database connected; clears startup banner.
5. `temporarily_unavailable`: Transient `5xx` from readiness probe while restarting.
6. `failed`: Cold-start window expired or invalid configuration; displays **Retry Connection** button.

**Guarantees:**
- User-selected photographs, audio files, coordinates, notes, and `X-Echoes-Session` ID remain preserved throughout connection retries.
- Zero artificial keep-alive traffic or busy-polling loops.
- `POST` inference requests never auto-retry automatically without user confirmation unless guarded by server-side duplicate fingerprinting.

---

## 2. Centralized API Error Handling & Timeouts

`apiRequest` in [api.ts](file:///d:/ooty%20hacks/frontend/src/lib/api.ts) wraps every request with:
- Merged `AbortController` timeouts (`12 s` health/ready, `30 s` GET analytics, `90–120 s` POST inference & PDF generation).
- Safe idempotent `GET`-only retry (`maxGetRetries = 1`) honoring numeric and HTTP-date `Retry-After` headers.
- User-friendly HTTP status translation (`400`, `401`, `403`, `404`, `413`, `415`, `422`, `429`, `502`, `503`, `504`) without leaking stack traces or secrets.
- `submittingRef` double-submit lock in [InvestigatePage.tsx](file:///d:/ooty%20hacks/frontend/src/pages/InvestigatePage.tsx) preventing duplicate concurrent `POST /api/investigate` triggers.

---

## 3. Memory Profile & Render Synchronization

Measured locally under `ECHOES_INFERENCE_RUNTIME=onnx`, `ECHOES_ONNX_NUM_THREADS=1`, `ECHOES_PRELOAD_MODELS=true`, PyTorch & Pandas unimported (`torch_imported=False`, `pandas_imported=False`):
- Process baseline (`psutil` + Python): `18.87 MB`
- Post FastAPI import: `91.20 MB`
- Post ONNX EfficientNet-B0 image + MIL audio startup preload: `213.71 MB`
- Image / Audio / Multimodal / Duplicate / PDF steady-state RSS: `222.38 MB` → `231.48 MB`
- Peak observed working set RSS: `328.25 MB` (leaving ~`183.75 MB` operational headroom under Render Free's `512 MB` ceiling).

All modified backend runtime modules (`backend/app/services/presentation.py`, `reporting.py`, `validation.py`, `db/*`, `routers/*`, `src/echoes/investigation/engine.py`) are synchronized into `deployment/render/` cleanly with zero binaries, datasets, or PyTorch/Pandas top-level imports.

---

## 4. Deployment & Rollback

### Safe Deployment Order
1. Verify all automated tests (`python -m pytest -q`) and frontend build (`cd frontend && npm run lint && npm run build`) pass with zero live Neon mutations.
2. Push reviewed commits to GitHub `main` (Render auto-builds `deployment/render/Dockerfile` and runs `_apply_non_destructive_migrations()` idempotently on Neon startup; Vercel builds `frontend/`).
3. Smoke-check live `/api/health`, `/api/ready`, image/audio investigation, duplicate warning, and PDF download on production URLs.

### Non-Destructive Rollback
- **Application Rollback:** Redeploy the previous Git commit on Render & Vercel. All added `observations` columns (`image_sha256`, `audio_sha256`, `image_phash`, `evidence_fingerprint`, `is_duplicate`, `duplicate_of_observation_id`, `duplication_status`, `is_independent_evidence`) are nullable or defaulted, so earlier backend versions continue operating without table drops.
- **Database Safety:** Never run `DROP TABLE` or `TRUNCATE` on production Neon PostgreSQL.
