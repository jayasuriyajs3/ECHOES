# ECHOES — Implementation Roadmap

This roadmap tracks incremental phases from initialization through deployment. **Only Phase 1 is complete.**

## Phase 1: Project Initialization & Environment Verification (COMPLETED)
- **Status:** Implemented & Tested
- Inspect workspace/references and profile local hardware (Windows 11, Intel i5-13420H, 16 GB RAM, NVIDIA RTX 4050 Laptop 6 GB VRAM, Python 3.12.10).
- Create directory layout (`src/echoes/`, `ghost_population/`, `datasets/`, `models/`, `configs/`, `docs/`, `scripts/`, `tests/`).
- Create `.venv` with Python 3.12 and install core scientific/utility dependencies (no heavy DL frameworks yet).
- Create YAML configuration files, `.env.example`, `.gitignore`, `README.md`, and core planning documentation.
- Build and run `scripts/check_environment.py` and Phase 1 `pytest` suite.

## Phase 2: Dataset Discovery, Verification & Acquisition (PROPOSED)
- Verify actual availability, licensing, and sample counts of Western Ghats & Nilgiris bird audio, images, soundscapes, environmental noise, and ecological metadata.
- Finalise the target species list in `configs/species.yaml` based solely on verified multimodal data.
- Acquire raw datasets into `datasets/raw/`, build manifest/metadata tables, and establish leak-free `train` / `val` / `test` splits (`datasets/splits/`), locking the real-world test split.

## Phase 3: Preprocessing, Cleaning & Baseline Hardware-Aware Setup (PROPOSED)
- Install PyTorch (CUDA-enabled for RTX 4050 6 GB) and audio/vision libraries (`torchaudio`, `librosa`, `timm`, `umap-learn`, etc.) inside `.venv`.
- Implement audio preprocessing (resampling, spectrogram generation, SNR/silence filtering), image preprocessing, and ecological feature extraction.
- Implement dataset cleaning, deduplication, and quality diagnostics.

## Phase 4: Baseline Audio, Vision & Noise Models (PROPOSED)
- Train and evaluate baseline audio species classifier, environmental noise detector, and overlapping biological signal detector.
- Train and evaluate baseline vision species classifier and multiple-animal detector.
- Evaluate all baselines on the locked real-world test split.

## Phase 5: Adaption AI Integration & Comparative Benchmarking (PROPOSED)
- Verify available Adaption AI SDK/API/UI capabilities and credentials.
- Execute dataset improvement/expansion, AutoScientist training, and visualization workflows (`datasets/adaption/`).
- Compare Adaption-enhanced models directly against Phase 4 baselines on the exact same untouched real-world test dataset.

## Phase 6: Open-Set Recognition, Self-Supervised Learning & Clustering (PROPOSED)
- Implement self-supervised representation learning and open-set novelty detection (energy/embedding distance/MSP).
- Implement clustering of `POTENTIALLY_UNFAMILIAR` observations to surface recurring unknown biological patterns.
- Enforce the 4-class output taxonomy (`KNOWN`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, `AMBIGUOUS`).

## Phase 7: Multimodal Fusion, Ecological Plausibility & Prioritization (PROPOSED)
- Fuse audio, vision, and ecological metadata with confidence calibration (e.g., temperature scaling) and uncertainty estimation.
- Build biodiversity analytics, scientific investigation prioritization ranking, and explainable evidence report generation.

## Phase 8: Ghost Population Bonus Module (PROPOSED)
- Implement isolated `ghost_population/` pipeline: detection bias correction, occupancy modeling, genuine vs. misleading loss detection, `CAL`/`BLIND` separation, uncertainty quantification, budget-constrained field optimization, and offline inference.

## Phase 9: Interactive Dashboard, Backend API & Final Evaluation (PROPOSED)
- Build FastAPI/Python backend (`backend/`) and interactive web frontend (`frontend/`, Node.js v24) for evidence inspection, clustering visualization, investigation queue, and Ghost Population analytics.
- Run end-to-end verification, ablation studies, and hackathon presentation artifacts.
