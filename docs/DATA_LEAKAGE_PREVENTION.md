# ECHOES — Data Leakage Prevention & Split Design

> **Phase 2 Status:** Policy and technical split design defined. Final media splits in `datasets/splits/` will **not** be generated until raw audio, images, and soundscapes are acquired and checksummed in Phase 3.

## 1. Mandatory Leakage Guardrails

1. **Strict Separation of Known vs. Held-Out Unfamiliar Species**
   - Known species (`known_species_ids`) and held-out unfamiliar species (`holdout_unfamiliar_species_ids`) are partitioned at the species level before any model training or representation fine-tuning.
   - Held-out unfamiliar species **never** appear in closed-set supervised training splits (`train`, `val`).

2. **Secondary Audio Label Audit (Critical BirdCLEF Rule)**
   - BirdCLEF 2024 `train_metadata.csv` contains **1,892 recordings** with `secondary_labels` (background species vocalising in the same clip).
   - **Rule:** Before constructing `train` / `val` audio splits for known species, any recording whose `secondary_labels` contains **any held-out unfamiliar species code** MUST be removed from closed-set `train` and `val` (or masked/quarantined) so the model never implicitly sees unfamiliar vocalizations during supervised training.
   - Likewise, recordings containing multiple known species in `secondary_labels` are tracked separately for overlapping-signal evaluation rather than treated as single-species pure negatives.

3. **Grouped Splitting by Recording Source, Author, Observation & Site**
   - **Audio (`train_metadata.csv`):** Group by `(author, rounded_lat_lon)` or Xeno-canto recording cluster / sequence ID (`XC` IDs recorded by the same author at the same location/day often capture the same individual bird). All recordings from the same `(author, location_cluster)` stay within the same split (`train`, `val`, or `test`).
   - **Images (iNaturalist):** Group by `observation_id`, `user_id` (contributor), and `observed_on` date/location so multiple angles of the same bird or same-day photo burst never straddle `train` and `test`.
   - **Soundscapes (Zenodo 16881041):** Group strictly by recording site / ARU deployment location (`Valparai` vs `Kodaikanal` / site ID) and keep soundscape test recordings wholly isolated from supervised training.

4. **Duplicate & Near-Duplicate Filtering Prior to Splitting**
   - Audio: Check exact file SHA-256 checksums, `url` duplicates (1 duplicate URL already flagged in BirdCLEF 2024 metadata), and identical `(author, latitude, longitude, duration)` candidates.
   - Images: Check exact SHA-256 checksums and perceptual hashes (`pHash` / `dHash`) before assigning splits so re-uploaded or cropped copies cannot cross split boundaries.

5. **Augmentation & Synthetic Data Quarantine**
   - All offline augmentations (SNR noise mixing with ESC-50, time/frequency masking, overlapping-call synthesis, visual blur/occlusion/low-light degradation) are generated **only from the `train` split** (or `val` separately for stress testing, clearly tagged) and stored in `datasets/synthetic/`.
   - **Real-World Test Set Purity:** The real-world `test` split in `datasets/splits/` contains **only unaugmented real observations** and is locked before both baseline training and Adaption AI workflows.

6. **Novelty Validation vs. Final Unfamiliar Test Species**
   - Where sample availability allows, partition the 4 held-out unfamiliar species into:
     - **Novelty Threshold Tuning (Val-Unfamiliar):** 1–2 held-out species used only to calibrate open-set rejection thresholds / clustering hyperparameters (`POTENTIALLY_UNFAMILIAR` vs. `AMBIGUOUS`).
     - **Locked Open-Set Test (Test-Unfamiliar):** 2–3 held-out species never used for threshold tuning, evaluated once at final benchmarking.

7. **Cross-Dataset Overlap Checks**
   - **BirdCLEF 2024 ↔ Xeno-canto:** Deduplicate on Xeno-canto catalog number (`XC<id>`).
   - **BirdCLEF 2024 ↔ Zenodo 16881041:** Because Zenodo 16881041 notes partial overlap with BirdCLEF 2024 hidden test soundscapes, Zenodo soundscapes must be treated as **evaluation / unlabelled-only** unless explicitly partitioned by site and verified disjoint.
   - **iNaturalist ↔ GBIF:** Deduplicate on iNaturalist observation ID / `occurrenceID` so ecological priors do not leak test-observation coordinates verbatim into training features.
   - **ESC-50 ↔ Bird Audio:** Exclude ESC-50 bird classes (`chirping_birds`, `crow`) from pure environmental `NOISE` negatives.

8. **Ghost Population Isolation**
   - `ghost_population/datasets/` (`CAL` and `BLIND` partitions) remains strictly separated from primary ECHOES species-recognition splits.
