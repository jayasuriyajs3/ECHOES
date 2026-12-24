# ECHOES — Multimodal Biodiversity Discovery and Investigation Platform

**Hackathon:** Ooty Hacks 2026 — Mission 02: Beyond the Canopy (+ 12th-Hour Bonus Mission: *The Ghost Population*)  
**Team:** **COGNEXA** &bull; **Team ID:** `OTY114`  
**Production Frontend:** https://echoeswildlife.vercel.app  
**Production Backend API:** https://echoes-wildlife-api.onrender.com  

---

## Overview

**ECHOES** is a full-stack multimodal wildlife discovery and ecological intelligence platform built for the **Western Ghats and Nilgiris**. It combines calibrated computer vision, multi-instance bioacoustics, open-set novelty detection, GBIF ecological plausibility verification, duplicate evidence protection, Adaption AI fine-tuning intelligence, and sampling-bias ecological modeling into a production-ready web application.

Every wildlife observation resolves transparently into one of **five scientific outcomes**:
- `KNOWN` — Matches a validated indicator species with high calibrated confidence and prototype proximity.
- `POTENTIALLY_UNFAMILIAR` — Deviates in calibrated confidence, entropy, or prototype distance; escalated cleanly without forcing a closed-set species label.
- `AMBIGUOUS` — Conflicting visual vs. acoustic candidates or borderline confidence/quality requiring review.
- `NOISE` — Predominantly environmental noise or non-avian/silent signal; excluded from species counts.
- `INSUFFICIENT_EVIDENCE` — Missing, corrupted, or insufficient signal/ecological metadata.

> **Scientific Integrity Guardrail:** Automated assessments support field investigation—ECHOES never autonomously claims the discovery of a new species without specialist taxonomic verification.

---

## Core Architecture & Features

### 1. Multimodal Wildlife Recognition & Open-Set Engine (`src/echoes/`, `backend/`)
- **Vision Pipeline:** ONNX Runtime CPU `EfficientNet-B0` with temperature calibration (`T = 1.2563`), Laplacian blur & brightness screening, and open-set cosine prototype novelty distances across `1,700` validated photographs covering `10` indicator species (`SP` closed-set) and `4` unfamiliar reference species.
- **Bioacoustic Pipeline:** ONNX Runtime CPU `EfficientNet-B0 MIL` (`topk_mean`) over `32 kHz` mono log-mel spectrograms (`5s` windows) with temperature calibration (`T = 2.3381`), segment consistency scoring, silence/SNR diagnostics, and `1,742` validated bird recordings.
- **Ecological Plausibility:** Cross-checks candidates against cleaned Western Ghats & Nilgiris GBIF records with held-out unfamiliar species protection.
- **Duplicate Evidence Integrity & Clustering:** SHA-256 byte-hash deduplication scoped strictly per isolated user session (`X-Echoes-Session`), plus modality-separated cosine similarity clustering (`image` / `audio`) for recurring unfamiliar anomalies.
- **Downloadable A4 PDF Dossiers:** Multi-page ReportLab scientific reports (`GET /api/reports/{id}/download`) with wrapped tables, native confidence visualizations, provenance metadata, and integrity notices.
- **Render Free 512 MB Optimization:** Pure ONNX Runtime CPU inference + private Hugging Face Hub (`suriyajs03/echoes-wildlife-models`) SHA-256 artifact retrieval keeps startup RAM around `218 MB` (`328 MB` peak under load) with PostgreSQL (`Neon`) / SQLite persistence.

### 2. Adaption AI AutoScientist Intelligence (`src/echoes/adaption/`, `backend/app/providers/`)
- **Curated Fine-Tuning:** `google/gemma-3-4b-pt` fine-tuned with LoRA (`r = 32`, `alpha = 64`, `3` epochs) over `1,709` curated instruction records (`1,502` retained baseline + `207` validated enhancements; `2,202` ungrounded synthetic rows rejected; `342` isolated holdout records with `0` overlap).
- **Guardrails & Honest Separation:** Platform-reported `95.35%` internal win rate is clearly distinguished from local `10/342` 4-bit GPU pilot evaluation (`332` remaining marked pending) and bird classification accuracy. Non-override scientific guardrails automatically fall back to `deterministic_evidence_engine_v2` in production.

### 3. Bonus Mission: The Ghost Population (`ghost_population/`)
*"Discover what is truly disappearing, not merely what is no longer being detected."*
- **Dataset Cleaning:** Audited `120` survey sites (`60 CAL` labelled / `60 BLIND` unlabelled), `10` species (`SP01`–`SP10`), `4` waves (`W0`–`W3`), `5,760` cleaned surveys, and `57,600` cleaned detector rows—resolving `1,153` duplicate records, collapsing `743` ID join mismatches to `0`, fixing `%`/boolean formatting, and keeping `443` zero-active outages as neutral (`LLR = 0`).
- **Modeling (`M3_Hybrid_Dynamic_HMM_Bayes`):** Pairs fold-isolated replicate sensor calibration (`F1` vs. `F2` firmware bias & effort weighting) with a 4-wave Forward-Backward Dynamic Hidden Markov Occupancy Smoother, Habitat GBDT, and 15-resample site-cluster bootstrap uncertainty.
- **CAL 5-Fold Site-Grouped CV Results (`n = 2,400`):**
  - **Accuracy@0.5:** `89.17%` | **ROC-AUC:** `0.95145` | **PR-AUC:** `0.95545`
  - **Log Loss:** `0.28128` (`-31.14%` vs. Logistic baseline) | **Brier Score:** `0.08260` (`-36.71%`)
  - **Regional Trend MAE:** `0.01497` (`-71.52%`, exposing genuine decline in `CENTRAL` vs. outage illusion in `NORTH` and `100%` Firmware `F2` false-alarm surge in `SOUTH`)
- **Constrained MILP Optimizer:** Exact 0–1 integer linear programming (`scipy.optimize.milp`) allocates `30 / 30` resource units across `20` BLIND verification sites (`CENTRAL: 4`, `NORTH: 8`, `SOUTH: 8`), satisfying all `12/12` validation checks cleanly while keeping precomputed API endpoints lightweight for Render Free.

### 4. Interactive Research Frontend (`frontend/`)
- React 19 + TypeScript + Vite + Tailwind CSS v4 application (`Overview`, `Analytics Dashboard`, `Investigate` 4-step workbench with interactive ecological map, `Observations` history, `Clusters & Alerts`, `Ghost Population` dashboard + PDF export, `Adaption AI`, `Model Intelligence`, and `Species Explorer` with verified local `.webp` CC0/CC-BY imagery).

---

## Project Structure

- `backend/app/` — FastAPI app, ONNX pipeline routers, Ghost Population API (`/api/ghost/*`), SQLAlchemy repositories, and ReportLab PDF generators
- `src/echoes/` — Core vision, bioacoustic, open-set, fusion, ecological plausibility, and Adaption guardrail modules
- `ghost_population/` — Independent Ghost Population preprocessing, HMM-Bayes modeling, MILP optimization, and service modules
- `frontend/` — Responsive React research UI (`npm run lint`, `vite build`, Playwright E2E)
- `deployment/render/` — Synchronized lightweight Render Free Docker image (`requirements-render.txt`, `Dockerfile`)
- `configs/` — YAML configuration for species scope, datasets, and Ghost Population
- `scripts/` — CLI pipelines for ONNX checks, Adaption evaluation, Ghost Population audit/train/optimize/evaluate, and PDF verification
- `tests/` — Automated pytest regression suites (core ECHOES, Phase 13D/13E/13F, and Ghost Population)
- `docs/` & `reports/` — Technical specifications, evaluation summaries, charts, and traceability docs

---

## Local Development & Verification

### Backend & Tests (Python 3.12, CPU ONNX Mode)
```powershell
# Run automated backend & Ghost Population tests with isolated temporary SQLite
$env:ECHOES_DATABASE_URL = ""
$env:ECHOES_PRELOAD_MODELS = "true"
.\.venv\Scripts\python.exe -m pytest -q

# Start local ONNX CPU backend on port 7860
$env:ECHOES_INFERENCE_RUNTIME = "onnx"
$env:ECHOES_DEVICE = "cpu"
$env:ECHOES_EXPLANATION_PROVIDER = "deterministic"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 7860
```

### Frontend & Playwright End-to-End Verification
```powershell
cd frontend
npm install
npm run lint
npm run build

# Start dev server
npm run dev -- --host 127.0.0.1 --port 5173

# Run Playwright E2E tests (with backend on 7860 and frontend on 5173)
npx playwright test
```

### Reproducing the Ghost Population Pipeline (Offline CPU)
```powershell
.\.venv\Scripts\python.exe scripts/ghost_audit.py
.\.venv\Scripts\python.exe scripts/ghost_preprocess.py
.\.venv\Scripts\python.exe scripts/ghost_eda.py
.\.venv\Scripts\python.exe scripts/ghost_train_baseline.py
.\.venv\Scripts\python.exe scripts/ghost_train_advanced.py
.\.venv\Scripts\python.exe scripts/ghost_optimize.py
.\.venv\Scripts\python.exe scripts/ghost_predict.py
.\.venv\Scripts\python.exe scripts/ghost_evaluate.py
.\.venv\Scripts\python.exe scripts/ghost_export_frontend_payload.py
```

---

## Key Documentation
- [GHOST_CHALLENGE_REQUIREMENTS.md](file:///d:/ooty%20hacks/docs/GHOST_CHALLENGE_REQUIREMENTS.md) & [GHOST_POPULATION_SOLUTION.md](file:///d:/ooty%20hacks/docs/GHOST_POPULATION_SOLUTION.md)
- [GHOST_POPULATION_PRESENTATION.md](file:///d:/ooty%20hacks/docs/GHOST_POPULATION_PRESENTATION.md) & [GHOST_POPULATION_API_CONTRACT.md](file:///d:/ooty%20hacks/docs/GHOST_POPULATION_API_CONTRACT.md)
- [SCIENTIFIC_DECISION_PRESENTATION.md](file:///d:/ooty%20hacks/docs/SCIENTIFIC_DECISION_PRESENTATION.md) & [PDF_REPORT_DESIGN.md](file:///d:/ooty%20hacks/docs/PDF_REPORT_DESIGN.md)
- [PRODUCTION_RELIABILITY.md](file:///d:/ooty%20hacks/docs/PRODUCTION_RELIABILITY.md) & [DUPLICATE_EVIDENCE_HANDLING.md](file:///d:/ooty%20hacks/docs/DUPLICATE_EVIDENCE_HANDLING.md)
