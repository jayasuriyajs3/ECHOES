# ECHOES — Multimodal Biodiversity Discovery and Investigation Platform

**Hackathon:** Ooty Hacks 2026 — Mission 02: Beyond the Canopy  
**Current Status:** Phase 1 Complete (Project Initialization & Environment Verification)

## Overview

**ECHOES** is a multimodal biodiversity discovery and investigation platform designed to analyse wildlife audio recordings, animal images, environmental noise, and ecological metadata. Its initial focus is birds of the **Western Ghats** and **Nilgiris** for which real paired/matching audio and image datasets are verified.

Every observation processed by ECHOES is routed into one of four operational categories:
- `KNOWN`
- `POTENTIALLY_UNFAMILIAR`
- `NOISE`
- `AMBIGUOUS`

> **Scientific Integrity Guardrail:** ECHOES never automatically claims the discovery of a new species. Unfamiliar observations are surfaced, clustered, ecologically contextualised, and prioritized for human scientific review.

## Architecture Highlights

1. **Primary Multimodal Pipeline (`src/echoes/`)**:
   - Multi-source ingestion, cleaning, and optimization
   - Audio species recognition, environmental noise detection, and overlapping biological signal detection
   - Vision species recognition and multiple-animal detection
   - Self-supervised representation learning, open-set unknown recognition, and unfamiliar cluster discovery
   - Multimodal evidence fusion, ecological plausibility analysis, calibrated uncertainty, and investigation prioritization
2. **Adaption AI Integration (`src/echoes/adaption/`, `datasets/adaption/`)**:
   - Planned lifecycle integration across dataset invention/quality/expansion, AutoScientist training, visualization, and self-improving deployment—evaluated against an untouched real-world test split.
3. **Ghost Population Bonus Module (`ghost_population/`)**:
   - Isolated module for detection bias correction, occupancy estimation, genuine vs. misleading ecological loss detection, `CAL`/`BLIND` site separation, uncertainty estimation, budget-constrained field optimization, and offline inference.

## Project Structure

- `configs/` — YAML configuration files (`config.yaml`, `species.yaml`, `datasets.yaml`, `training.yaml`)
- `datasets/` — Data storage tiers (`raw/`, `interim/`, `processed/`, `synthetic/`, `adaption/`, `splits/`, `metadata/`)
- `src/echoes/` — Core ECHOES Python packages
- `ghost_population/` — Isolated Ghost Population bonus challenge module
- `models/` — Pretrained, trained, and checkpoint storage
- `scripts/` — CLI utilities including `check_environment.py`
- `tests/` — Automated test suite (`pytest`)
- `docs/` — Architecture, roadmap, requirement traceability, Adaption AI, and dataset strategy docs
- `backend/` & `frontend/` — Reserved for later API and interactive dashboard phases

## Quickstart (Phase 1)

```powershell
# Activate virtual environment (Python 3.12)
.\.venv\Scripts\Activate.ps1

# Run environment verification
python scripts/check_environment.py

# Run Phase 1 automated tests
pytest -v
```
