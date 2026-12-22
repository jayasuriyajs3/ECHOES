# ECHOES — Requirement Traceability Matrix

> **Transparency Legend:**
> - **Implemented & Tested:** Code exists in the workspace and passed verification/tests.
> - **In Progress (Phase 2 Verified):** Metadata/availability verified or selection scripts implemented and tested.
> - **Scaffolded (Config/Dirs Only):** Directories or configuration placeholders created; executable logic pending future phases.
> - **Proposed (Not Yet Implemented):** Planned for Phases 3–9.
>
> **Reference Verification (Phase 2):** Verified directly against [PS2_1.pdf](file:///d:/ooty%20hacks/references/PS2_1.pdf) (Mission 02: Beyond the Canopy) and [PS2_THE_GHOST_POPULATION_Participant_Mission.pdf](file:///d:/ooty%20hacks/references/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf) (12th-Hour Bonus Mission: The Ghost Population).

| ID | Requirement | Source Reference | Intended Implementation | Evaluation Method | Current Status |
|---|---|---|---|---|---|
| REQ-01 | Project initialization, directory layout & Python `.venv` | Foundation | `src/echoes/`, `ghost_population/`, `datasets/`, `.venv`, `requirements.txt` | `scripts/check_environment.py`, `pytest` | **Implemented & Tested** (Phase 1) |
| REQ-02 | Reproducible configuration & credential safety | Foundation | `configs/*.yaml` (seed 42), `.env.example`, `.gitignore` | YAML schema/value `pytest` tests | **Implemented & Tested** (Phase 1) |
| REQ-03 | System hardware & environment verification | Foundation | `scripts/check_environment.py`, `reports/environment_report.json` | Script execution & JSON report check | **Implemented & Tested** (Phase 1) |
| REQ-04 | Heterogeneous dataset integration (audio, camera-trap imagery, noise, taxonomy, ecological metadata) | `PS2_1.pdf` §3, §4.A | `src/echoes/ingestion/`, `scripts/analyse_birdclef.py`, `scripts/check_image_availability.py`, `configs/species.yaml` | Metadata audit, API availability checks, manifest integrity | **In Progress (Phase 2 Verified)** |
| REQ-05 | Handle missing values, duplicates, inconsistent annotations & dataset cleaning | `PS2_1.pdf` §3, §4.A | `src/echoes/ingestion/birdclef.py`, `src/echoes/preprocessing/`, `docs/DATA_LEAKAGE_PREVENTION.md` | Duplicate/missing audit & unit tests | **In Progress (Phase 2)** |
| REQ-06 | Audio-based species recognition (wildlife vocalisations) | `PS2_1.pdf` §4.B | `src/echoes/audio/` | Macro-F1, Top-1 Acc, PR-AUC on test split | **Proposed** (Phase 4) |
| REQ-07 | Visual species recognition (low-quality, blurred, partially obstructed frames) | `PS2_1.pdf` §4.B | `src/echoes/vision/` | Macro-F1, Top-1 Acc, degradation robustness | **Proposed** (Phase 4) |
| REQ-08 | Separate environmental noise from meaningful biological signals | `PS2_1.pdf` §1, §4.B | `src/echoes/audio/` | Noise vs. bio F1 & false-alarm rate | **Proposed** (Phase 4) |
| REQ-09 | Overlapping biological signal detection (acoustic) | `PS2_1.pdf` §1, §4.B | `src/echoes/audio/` | Multi-label F1 / mAP on soundscapes | **Proposed** (Phase 4) |
| REQ-10 | Multiple animal observations detection (visual) | `PS2_1.pdf` §4.B | `src/echoes/vision/` | Multi-animal detection mAP / multi-label F1 | **Proposed** (Phase 4) |
| REQ-11 | Combine acoustic, visual & ecological evidence; resolve conflicts; handle missing modalities | `PS2_1.pdf` §4.C | `src/echoes/fusion/` | Modality-dropout & fused vs. unimodal F1 | **Proposed** (Phase 7) |
| REQ-12 | Assess ecological plausibility using habitat & environmental info | `PS2_1.pdf` §4.C, §4.F | `src/echoes/ecology/` | Range/elevation plausibility checks | **Proposed** (Phase 7) |
| REQ-13 | Self-supervised representation learning from unlabelled observations | `PS2_1.pdf` §2, §4.D | `src/echoes/self_supervised/` | Linear probe & embedding clustering quality | **Proposed** (Phase 6) |
| REQ-14 | Cluster related unfamiliar acoustic & visual observations; distinguish bio patterns from artefacts | `PS2_1.pdf` §4.D | `src/echoes/clustering/` | Silhouette, NMI/ARI on held-out species | **Proposed** (Phase 6) |
| REQ-15 | Open-set 4-way classification (`KNOWN`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, `AMBIGUOUS`); never force unfamiliar into known classes or claim new species | `PS2_1.pdf` §4.E | `configs/config.yaml`, `src/echoes/open_set/`, `src/echoes/fusion/` | AUROC, FPR@95TPR, policy assertion tests | **Scaffolded (Config + Holdout Design)** |
| REQ-16 | Biodiversity trends, confidence scores, explainable evidence & scientific investigation prioritisation | `PS2_1.pdf` §4.F | `src/echoes/ecology/`, `src/echoes/investigation/` | ECE, ranking precision@K, evidence report checks | **Proposed** (Phase 7) |
| REQ-17 | Interactive biodiversity intelligence dashboard (species results, spectrograms, camera-trap, clusters, trends, priorities) | `PS2_1.pdf` §5 | `backend/`, `frontend/` | API integration tests & UI workflow checks | **Proposed** (Phase 9) |
| REQ-18 | Mandatory Adaption AI lifecycle integration & fair test comparison | Hackathon Mandate | `src/echoes/adaption/`, `datasets/adaption/`, `docs/ADAPTION_AI_PLAN.md` | Baseline vs. Adaption on identical untouched test split | **Scaffolded (Plan & Schema)** |
| REQ-19 | Comprehensive model evaluation suite | `PS2_1.pdf` §6 | `src/echoes/evaluation/` | Automated benchmark & ablation suite | **Proposed** (Phases 4–7) |
| REQ-20 | Ghost Population bonus module: bias correction, occupancy, genuine vs. misleading loss, `CAL`/`BLIND` separation, uncertainty, 30-unit budget (>=2 sites/region), offline | `PS2_THE_GHOST_POPULATION_Participant_Mission.pdf` §1–§3 | `ghost_population/` | Isolated unit/eval tests on `CAL` & `BLIND`, offline & budget constraint tests | **Scaffolded (Dirs Only)** |
