# ECHOES — Project Overview

**Project Name:** ECHOES (Multimodal Biodiversity Discovery and Investigation Platform)  
**Hackathon:** Ooty Hacks 2026 — Mission 02: Beyond the Canopy  
**Phase:** Phase 1 (Initialized; no models trained or datasets acquired yet)

## 1. Mission & Scientific Scope

ECHOES analyses wildlife audio recordings, animal images, environmental noise, and ecological metadata to:
1. Recognise known wildlife species reliably across audio and visual modalities.
2. Detect environmental noise, overlapping biological signals, and multi-animal observations.
3. Identify potentially unfamiliar observations via open-set recognition and self-supervised representation learning, clustering recurring unfamiliar biological patterns.
4. Fuse multimodal evidence with ecological plausibility checks and calibrated uncertainty.
5. Prioritise scientific investigations and produce explainable evidence reports via an interactive dashboard.

The initial taxonomic and geographic focus is **birds of the Western Ghats and Nilgiris** where both real audio and real image datasets are verified to exist. The final species list will be determined only after Phase 2 dataset verification.

## 2. Four-Category Observation Decision Policy

Every observation evaluated by ECHOES must map to exactly one of four categories:
- `KNOWN`: High-confidence match to a verified known species, consistent with ecological plausibility and calibrated thresholds.
- `POTENTIALLY_UNFAMILIAR`: Biologically plausible signal/observation exhibiting significant novelty or out-of-distribution evidence relative to known species representations.
- `NOISE`: Non-biological or environmental background disturbance (wind, rain, traffic, equipment artefacts) without actionable target biological evidence.
- `AMBIGUOUS`: Low-confidence, conflicting cross-modal, overlapping, or high-uncertainty observation requiring human review or additional evidence.

> **Core Guardrail:** ECHOES never automatically claims the discovery of a new species. Unfamiliar patterns are surfaced as `POTENTIALLY_UNFAMILIAR` candidates with supporting clusters, spectrograms/crops, and ecological metadata for human expert investigation.

## 3. System Modules

### 3.1 Core ECHOES Package (`src/echoes/`)
- `ingestion/`: Multi-source dataset loaders and metadata indexing.
- `preprocessing/`: Audio resampling/denoising/segmentation, image normalization, and metadata standardization.
- `augmentation/`: Acoustic and visual augmentations (time/frequency masking, SNR mixing, geometric/photometric transforms).
- `audio/`: Audio species recognition, environmental noise classification, overlapping biological signal detection.
- `vision/`: Visual species recognition and multiple-animal detection.
- `self_supervised/`: Self-supervised embedding extraction and representation learning.
- `open_set/`: Open-set recognition and novelty scoring.
- `clustering/`: Density/hierarchical clustering of unfamiliar observations into recurring candidate groups.
- `fusion/`: Multimodal evidence fusion and calibrated uncertainty estimation.
- `ecology/`: Ecological plausibility scoring (elevation, habitat, geography, seasonality) and biodiversity analytics.
- `investigation/`: Scientific investigation prioritization and explainable AI evidence report generation.
- `evaluation/`: Closed-set, open-set, calibration, clustering, and baseline-vs-Adaption benchmarking.
- `adaption/`: Integration adapters for Adaption AI dataset and AutoScientist workflows.
- `utils/`: Shared configuration, seeding, logging, and I/O helpers.

### 3.2 Mandatory Adaption AI Integration
Adaption AI is integrated into the data and model lifecycle (dataset quality/expansion, AutoScientist training, visualization, and optional self-improving deployment) and benchmarked against baseline models on the exact same untouched real-world test split.

### 3.3 Ghost Population Bonus Module (`ghost_population/`)
Maintained strictly separate from `src/echoes/` so it complements rather than dominates the main project:
- Detection bias correction & species occupancy estimation
- Genuine vs. misleading ecological loss detection
- Strict `CAL` (calibration) and `BLIND` site separation
- Uncertainty estimation & budget-constrained field investigation optimization
- Offline inference capability

## 4. Reference Status Note (Phase 1)

At the time of Phase 1 execution, the `references/` directory was empty (no proposal PDFs, problem statement PDFs, or surprise challenge instruction files were present in the workspace). All design requirements captured in Phase 1 reflect the Mission 02 specification provided by the user and will be cross-verified immediately if reference PDFs are added.
