# ECHOES — Dataset Strategy

## 1. Geographic & Taxonomic Focus

- **Region:** Western Ghats and Nilgiris (montane shola-grassland, evergreen, and moist deciduous habitats).
- **Initial Taxa:** Birds (`Aves`) with **verified availability of both real audio recordings and real photographs**, plus ecological occurrence metadata.
- **Species List Policy (Phase 1):** `configs/species.yaml` intentionally keeps `species: []`. No species names or counts are hardcoded or fabricated before verifying real dataset availability in Phase 2.

## 2. Directory Organization

| Directory | Purpose |
|---|---|
| `datasets/raw/audio/` | Unmodified downloaded bird vocalization recordings |
| `datasets/raw/images/` | Unmodified downloaded bird photographs |
| `datasets/raw/noise/` | Environmental background noise clips (wind, rain, insects, anthropogenic) |
| `datasets/raw/soundscapes/` | Continuous field soundscapes for overlapping biological signal testing |
| `datasets/raw/ecological/` | Occurrence records, elevation, habitat, seasonality, and checklist priors |
| `datasets/interim/` | Standardized formats (resampled WAVs, verified RGB images, deduplicated tables) |
| `datasets/processed/` | Model-ready tensors/spectrograms/feature tables |
| `datasets/synthetic/` | Local synthetic mixtures (e.g., overlapping calls + controlled SNR noise) |
| `datasets/adaption/input/` | Training-split exports prepared for Adaption AI workflows |
| `datasets/adaption/output/` | Cleaned, expanded, or synthesized artifacts returned by Adaption AI |
| `datasets/splits/` | Deterministic leak-free `train` / `val` / `test` manifests (seed `42`) |
| `datasets/metadata/` | Source licenses, recording IDs, recordist/observer IDs, checksums, and provenance |

## 3. Anti-Leakage & Quality Controls (Phase 2+)

1. **Grouped Splitting:** Recordings from the same recordist/site/event or bursts of identical photos must stay within a single split (`train`, `val`, or `test`) to prevent data leakage.
2. **Open-Set Holdout Partition:** A subset of verified species will be designated in Phase 2 as `holdout_unfamiliar_species_ids` (never seen during closed-set supervised training) to rigorously evaluate `POTENTIALLY_UNFAMILIAR` detection and unfamiliar clustering.
3. **Untouched Real Test Set:** The `test` split in `datasets/splits/` will contain only real verified observations and remain strictly untouched by synthetic augmentation or Adaption AI expansion, enabling unbiased comparison between baseline and Adaption-enhanced models.
4. **Ghost Population Separation:** Any site-level occupancy data (`CAL` and `BLIND` partitions) for the bonus module will live inside `ghost_population/datasets/` and remain separated from the primary ECHOES species-recognition splits.
