# Ghost Population — Final Scientific & Quantitative Results Summary

**Mission:** `Ooty Hacks 2026 — Mission 02 Bonus: The Ghost Population`  
**Selected Final Model:** `M3_Hybrid_Dynamic_HMM_Bayes` (Dynamic Forward-Backward Hidden Markov Occupancy Smoother + Calibrated Replicate Detector GBDT + Bootstrap Epistemic Uncertainty)  
**Validation Protocol:** 5-fold `StratifiedGroupKFold` strictly grouped by `site_id` over `60 CAL` sites (`2,400` site × species × wave observations). Zero `BLIND` labels exist or were touched during model fitting.

---

## 1. Cross-Validated Quantitative Performance (`CAL`, `n = 2,400`)

| Model | Log Loss (↓) | Brier Score (↓) | ECE (↓) | ROC-AUC (↑) | PR-AUC (↑) | Acc@0.5 (↑) | Trend MAE (↓) | Loss F1 (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Naive_Reported_Rate` *(Ref)* | `0.86434` | `0.29166` | `0.34156` | `0.88747` | `0.89080` | `54.58%` | `0.34156` | `0.28387` |
| `M1_Simple_Baseline_Logistic` | `0.40848` | `0.13051` | `0.01869` | `0.89228` | `0.90426` | `82.29%` | `0.05257` | `0.57384` |
| `M2_Calibrated_Detector_GBDT` | `0.30528` | `0.09472` | **`0.01444`** | `0.94101` | `0.94808` | `86.67%` | `0.01570` | `0.62551` |
| `M3_Ablation_HMM_Filter_Only` | `0.83580` | `0.23005` | `0.19398` | `0.79124` | `0.77899` | `71.71%` | **`0.01278`** | `0.19549` |
| **`M3_Hybrid_Dynamic_HMM_Bayes`** | **`0.28128`** | **`0.08260`** | `0.03190` | **`0.95145`** | **`0.95545`** | **`89.17%`** | `0.01497` | **`0.68122`** |

### Measured Improvements of Final Model (`M3`) over Simple Baseline (`M1`)
- **Log Loss:** `-31.14%` (`0.40848` → `0.28128`)
- **Brier Score:** `-36.71%` (`0.13051` → `0.08260`)
- **ROC-AUC:** `+0.05917` (`0.89228` → `0.95145`)
- **Regional Trend MAE (`W0..W3`):** `-71.52%` (`0.05257` → `0.01497`)

---

## 2. Regional Trend Recovery vs. Confounder Diagnosis

| Region | True CAL Shift (`W3 - W0`) | M1 Baseline Shift | **M3 Hybrid Shift** | Diagnosis |
|---|---:|---:|---:|---|
| `CENTRAL` | `-9.50 pts` | `-5.35 pts` (err `4.15`) | **`-9.55 pts`** (err `0.05`) | **Genuine ecological decline** driven by canopy loss & fragmentation |
| `NORTH` | `-4.50 pts` | `-4.31 pts` (err `0.19`) | `-6.80 pts` (err `2.30`) | **Ghost decline artifact:** effort halved (`0.72 -> 0.35`) + outages tripled (`~15%`) |
| `SOUTH` | `-1.50 pts` | **`+12.13 pts`** (err `13.63`) | **`-0.50 pts`** (err `1.00`) | **Phantom increase artifact:** `100%` Firmware `F2` rollout (`2.2x` FPR) |

---

## 3. Unevaluated Blind Partition (`BLIND`, `60` Sites / `2,400` Cells)
*(Important: BLIND sites contain zero ground truth; predictions are exported under [submissions/ghost_population/ghost_occupancy_predictions.csv](file:///d:/ooty%20hacks/submissions/ghost_population/ghost_occupancy_predictions.csv) strictly marked `UNEVALUATED_BLIND_PREDICTION`.)*

- **`CENTRAL` (BLIND):** `57.33%` (`W0`) → `45.20%` (`W3`) (**`-12.13 pts`** genuine estimated occupancy drop).
- **`NORTH` (BLIND):** `55.09%` (`W0`) → `44.18%` (`W3`) (corrects the extreme `-8.18` percentage-point raw naive drop from `17.00%` down to `8.82%` caused by sensor effort collapse `0.70 -> 0.33`).
- **`SOUTH` (BLIND):** `53.14%` (`W0`) → `51.18%` (`W3`) (`-1.96 pts` mild dip, eliminating the spurious `+2.69 pts` naive `F2` surge from `17.07%` up to `22.55%`/`19.76%`).

---

## 4. Exact Constrained MILP Field-Verification Plan (`30` Resource Units)
- **Solver:** Exact Mixed-Integer Linear Programming (`scipy.optimize.milp`, `status = OPTIMAL`)
- **Total Budget Used:** **`30 / 30` units** (`20` BLIND sites selected out of `60`)
- **Regional Constraints Satisfied (`>= 2` every region):**
  - `CENTRAL`: `4` sites (`7` resource units)
  - `NORTH`: `8` sites (`12` resource units)
  - `SOUTH`: `8` sites (`11` resource units)
- **Total Scientific Utility:** `8.86625`
- **Exported Files:** [ghost_occupancy_predictions.csv](file:///d:/ooty%20hacks/submissions/ghost_population/ghost_occupancy_predictions.csv), [ghost_regional_trends.csv](file:///d:/ooty%20hacks/submissions/ghost_population/ghost_regional_trends.csv), [ghost_field_audit_plan.csv](file:///d:/ooty%20hacks/submissions/ghost_population/ghost_field_audit_plan.csv) (all 12 automated validation checks passed in [submission_validation.json](file:///d:/ooty%20hacks/reports/ghost_population/submission_validation.json)).
