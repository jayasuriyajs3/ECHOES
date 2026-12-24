# Ghost Population — Phase 14B Exploratory Data Analysis Report

## 1. Key Scientific Insights Uncovered
1. **Why Raw Counts Mislead (`01_paradox_true_vs_naive_trends.png`):**
   - **CENTRAL (Genuine Collapse):** True occupancy dropped sharply from `51.0%` (`W0`) to `41.5%` (`W3`) driven by severe canopy loss, fragmentation surge, and disturbance increases (`04_habitat_trajectories_by_region.png`).
   - **NORTH (Ghost Decline Illusion):** Naive reported detections plunged (`15.9% -> 9.7%`) largely because operational effort collapsed by half (`0.72 -> 0.35`, with zero-active outages tripling to `14–19%`), whereas true occupancy fell far less steeply (`50.0% -> 45.5%`).
   - **SOUTH (Phantom Increase Illusion):** Switching **100% of surveys** to Firmware `F2` in `W2–W3` artificially inflated naive detection rate (`17.6% -> 23.2%`), hiding a gentle real decline (`54.0% -> 52.5%`).
2. **Sensor Firmware Bias (`03_firmware_sensitivity_and_fpr_bias.png`):**
   - Under true species absence (`Z=0`), `F2` generates false detections at `~8.8%` vs `~3.8%` on `F1`, with baseline score mean rising from `~0.17` to `~0.27`. Failing to stratify calibration by `firmware` guarantees overestimating `SOUTH` occupancy in `W2–W3`.
3. **Diel & Guild Detection Signatures (`05_guild_diel_modality_detectability.png`):**
   - Canopy/understory birds show sharp acoustic peak detectability at `dawn` (`~49%`), nocturnal mammals peak at `night` (`25–29%` vs `11%` day audio), and amphibians peak at `night` audio (`~30%`). Replicate likelihood modeling captures every interaction cleanly.
4. **CAL vs. BLIND Partition Balance (`06_species_shifts_and_partition_balance.png`):**
   - Both partitions are identically balanced (`20` sites/region, comparable elevation, canopy, effort trajectories, and firmware rollout). No covariate distribution mismatch blocks transfer of `CAL`-calibrated models to `BLIND`.

## 2. Generated EDA Figures (`reports/ghost_population/figures/eda/`)
- `01_paradox_true_vs_naive_trends.png`
- `02_effort_and_firmware_confounders.png`
- `03_firmware_sensitivity_and_fpr_bias.png`
- `04_habitat_trajectories_by_region.png`
- `05_guild_diel_modality_detectability.png`
- `06_species_shifts_and_partition_balance.png`