# ECHOES Bonus Challenge Technical Solution — The Ghost Population

## 1. Official Problem Statement
From [PS2_THE_GHOST_POPULATION_Participant_Mission.pdf](file:///d:/ooty%20hacks/references/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf): identify genuine ecological population shifts across survey waves (`W0..W3`) and separate them from misleading observation trends caused by changing sensor reliability (`Firmware F1 -> F2`) and coverage collapses (`active_minutes` drop & outages), then optimize a **30-unit field-verification budget** selecting **at least 2 sites per region**.

## 2. Scientific Motivation
*"Discover what is truly disappearing, not merely what is no longer being detected."* Conventional detector aggregation treats raw positive counts and detector alerts as proportional to abundance. When observation effort drops or classifier thresholds shift between software versions, raw trends invert ecological reality—wasting conservation budgets on phantom alerts while starving habitats undergoing genuine defaunation.

## 3. Dataset Description
Six CSV files under `datasets/ghost_challenge/` (`~2.37 MB`):
- `sites.csv` (`120` sites balanced `40` each across `CENTRAL`, `NORTH`, `SOUTH`; `audit_cost` 1–5; total `CAL=60`, `BLIND=60`).
- `species.csv` (`10` species `SP01..SP10` across `5` guilds with modality suitability and conservation weights `1..4`).
- `habitat_by_wave.csv` (`492` raw → `480` clean site × wave habitat trajectories).
- `surveys.csv` (`5,864` raw → `5,760` clean replicate logs; 12 replicates per site × wave split equally across audio/camera).
- `detector_outputs.csv` (`58,637` raw → `57,600` clean survey × species predictions).
- `reference_occupancy.csv` (`2,400` true binary presence labels strictly for the `60 CAL` sites).

## 4. Data Preprocessing (`ghost_population/preprocessing/cleaner.py`)
1. Canonicalized whitespace and casing on all IDs and categorical columns (`survey_id`, `wave`, `firmware`, `species_id`, `modality`, `time_of_day`), collapsing `743` apparent orphan detector keys down to `0` genuine orphans.
2. Parsed `reported_detection` (`'true'/'false'` → `1/0`) and percentage-formatted `model_score` strings (`'19.93%'` → `0.1993`).
3. Removed `12` habitat, `104` survey, and `1,037` detector formatting-masked duplicate rows deterministically keeping most complete rows.
4. Quarantined out-of-range sentinel noise (`-0.25`, `1.27`, `-0.12`, `1.14`, `-1.0`) to `NaN` with explicit `oob_flags`, and isolated `443` zero-active outage surveys (`4,430` detector rows) rather than imputing missing detections as true zeros.
5. Imputed within-site missing habitat curves via per-site linear interpolation (`groupby('site_id')`) with zero cross-site leakage.

## 5. Feature Engineering (`ghost_population/preprocessing/features.py`)
Engineered `71` panel columns spanning replicate effort weights, acoustic/visual quality degradation, diel-guild alignment, firmware-stratified (`F1` vs `F2`) score aggregates, and dynamic habitat trajectories (`delta_canopy_w0`, `delta_frag_w0`, `delta_disturb_w0`, `delta_water_w0`, step deltas), plus replicate Bayes Log-Likelihood Ratios.

## 6. Mathematical Formulation
For site $s$, species $k$, wave $t \in \{0,1,2,3\}$:
1. **Replicate Sensor Calibration:** Within each training fold, learn $P(Z_{s,k,t}=1 \mid y_{r}, X_{r})$ across operational replicates where $X_r$ includes `firmware`, `model_score`, `logit(model_score)`, `log1p(event_count)`, `reported_detection`, effort, degradation, and diel alignment. Compute bounded per-replicate Bayes log-likelihood ratio:
   $$\text{LLR}_{s,k,t,r} = \text{clip}\!\left(\operatorname{logit} P(Z=1 \mid y_r, X_r) - \operatorname{logit}\pi_{\text{train}},\ -5,\ +5\right)$$
   Sum over operational replicates ($\text{LLR}_r = 0$ during outages $active\_minutes = 0$) and apply overdispersion shrinkage $\lambda_{s,k,t} = \kappa \sum_{r} \text{LLR}_{s,k,t,r}$.
2. **Dynamic Markov Occupancy Process:** Latent state $Z_{s,k,t} \in \{0,1\}$ evolves with habitat-modulated persistence $\phi_t = P(Z_t=1 \mid Z_{t-1}=1, H_t, \Delta H_t)$ and colonization $\gamma_t = P(Z_t=1 \mid Z_{t-1}=0, H_t, \Delta H_t)$:
   $$P(Z_{0:3} \mid \mathbf{y}_{0:3}, \mathbf{H}_{0:3}) \propto \pi_0(H_0)\prod_{t=1}^{3} P(Z_t \mid Z_{t-1}, H_t)\prod_{t=0}^{3} \exp(\lambda_{s,k,t} \cdot \mathbb{I}[Z_t=1])$$
   Solved exactly via the 4-wave **Forward-Backward sum-product algorithm** (`DynamicMarkovOccupancyFilter`).
3. **Bootstrap Uncertainty & Constrained MILP Selection:** Site-cluster bootstrap quantifies epistemic standard deviation $\hat{\sigma}_{s,k,t}$ alongside Shannon entropy $H(\hat{p}_{s,k,t})$. Exact integer linear programming (`scipy.optimize.milp`) maximizes site utility subject to $\sum_s c_s x_s \le 30$ and $\sum_{s\in R} x_s \ge 2$ for every region.

## 7. Algorithm Selection & Comparison
- **Baseline (`M1_Simple_Baseline_Logistic`):** Effort-naive logistic regression on uncalibrated `naive_rep_rate`, `mean/max_model_score`, and `mean_effort_frac`.
- **Improved (`M2_Calibrated_Detector_GBDT`):** Fold-isolated Replicate Sensor Calibrator + Regularized HistGradientBoosting + Logistic blend over firmware-stratified LLR and dynamic habitat features.
- **Final Hybrid (`M3_Hybrid_Dynamic_HMM_Bayes`):** Combines calibrated `M2` posterior logits, Forward-Backward HMM marginal posteriors, adjacent-wave temporal lags, effort/firmware context, and site-cluster bootstrap CI.

## 8–10. Baseline, Improved & Final Model Architecture Summary
See Section 6–7 and [evaluation_summary.json](file:///d:/ooty%20hacks/reports/ghost_population/evaluation_summary.json). Best inner-CV tuned hyperparameters (`llr_shrinkage=0.14`, `hmm_weight=0.20`) balance Markov smoothing calibration without overconfidence.

## 11. Official Scoring Methodology
No fixed numeric leaderboard formula was defined in the PDF briefing; we evaluate with strict proper scoring and ecological validity rules: **Log Loss**, **Brier Score**, **ECE**, **ROC-AUC**, **PR-AUC**, **Accuracy@0.5**, **F1@0.5**, **Region × Wave Occupancy Trend MAE**, and **`W0 -> W3` Local Loss Detection ROC-AUC/F1** across 5-fold region-stratified `site_id`-grouped CV on the `60 CAL` sites.

## 12. Validation Results
- `M1 Baseline`: `LogLoss=0.40848`, `Brier=0.13051`, `ROC-AUC=0.89228`, `TrendMAE=0.05257`.
- `M2 Detector GBDT`: `LogLoss=0.30528`, `Brier=0.09472`, `ROC-AUC=0.94101`, `TrendMAE=0.01570`.
- `M3 Hybrid HMM-Bayes`: **`LogLoss=0.28128`** (`-31.14%`), **`Brier=0.08260`** (`-36.71%`), **`ROC-AUC=0.95145`** (`+0.0592`), **`TrendMAE=0.01497`** (`-71.52%`), `Acc=89.17%`.

## 13. Error Analysis & 14. Uncertainty Estimation
Higher predicted Shannon entropy (`ent_q` Q5 vs Q1) tracks empirical residual error monotonically (`07_uncertainty_and_ci_calibration.png`). Outage-heavy low-effort observations (`<0.45` effort) automatically carry higher entropy (`0.3083` vs `0.2433` nats) and feed directly into the MILP verification priority utility.

## 15. Final Predictions & Optimization
On the `60 BLIND` sites (`2,400` rows, explicitly marked `UNEVALUATED_BLIND_PREDICTION`), `M3` exposes `CENTRAL` (`57.33% -> 45.20%`) as the sharpest true ecological decline while correcting `NORTH` (`55.09% -> 44.18%`) and removing `SOUTH`'s `F2` phantom surge (`53.14% -> 51.18%`). Exact MILP selects `20` sites (`CENTRAL=4, NORTH=8, SOUTH=8`, total cost `30/30`).

## 16. Limitations
1. Trained purely on `60 CAL` sites; extrapolating to `60 BLIND` sites assumes shared firmware (`F1`/`F2`) miscalibration geometry.
2. Within-site linear habitat interpolation treats missing habitat waves linearly and omits unseen fine-scale microclimate variance.
3. No hidden BLIND ground truth is available locally; BLIND accuracy cannot be verified without field audits.

## 17. Reproducibility Instructions
```powershell
.\.venv\Scripts\python.exe scripts/ghost_audit.py
.\.venv\Scripts\python.exe scripts/ghost_preprocess.py
.\.venv\Scripts\python.exe scripts/ghost_eda.py
.\.venv\Scripts\python.exe scripts/ghost_train_baseline.py
.\.venv\Scripts\python.exe scripts/ghost_train_advanced.py
.\.venv\Scripts\python.exe scripts/ghost_optimize.py
.\.venv\Scripts\python.exe scripts/ghost_predict.py
.\.venv\Scripts\python.exe scripts/ghost_evaluate.py
.\.venv\Scripts\python.exe -m pytest tests/ghost_population -q
```

## 18. Future Improvements
Spatial Gaussian Process covariance across inter-site distances and joint multi-species co-occurrence correlation.

## 19. Relationship with Existing ECHOES Platform
Extends ECHOES from single-observation open-set audio/image classification into longitudinal, multi-site, sensor-debiased occupancy inference and constrained conservation resource allocation via [service.py](file:///d:/ooty%20hacks/ghost_population/inference/service.py).
