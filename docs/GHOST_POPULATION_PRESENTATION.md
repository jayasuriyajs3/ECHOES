# ECHOES Bonus Challenge Presentation Guide — The Ghost Population

## 1. The Problem in Simple English
Forest sensors showed a confusing story across three regions (`CENTRAL`, `NORTH`, `SOUTH`): `NORTH` looked like wildlife vanished overnight, `SOUTH` suddenly looked richer in biodiversity, and `CENTRAL` looked slightly lower. **Why?** Because in `NORTH`, field sensors suffered massive battery/outage failures (`active_minutes` dropped by half), while in `SOUTH`, a new detector firmware (`F2`) raised false alarms by `2.2x`. Meanwhile, real deforestation in `CENTRAL` was quietly wiping out species unnoticed. Our mission: **separate what is truly disappearing from what sensors merely stopped—or hallucinated—detecting.**

## 2. Why It Is Hard
- **Data corruption:** Nearly `1,150+` duplicate rows, percentage-formatted probabilities (`"19.93%"`), out-of-range sentinel noise (`-0.25`, `1.27`), lowercase IDs, and `443` dead sensor deployments.
- **Coupled confounders:** Outages mimic extinctions (`NORTH`), firmware upgrades mimic recovery (`SOUTH`), and correlated replicates fool naive Bayes into extreme `0.0%`/`99.9%` overconfidence.
- **Strict budget math:** Only `30` field-audit resource units exist across `60` blind sites, requiring `>= 2` sites per region.

## 3. Our Proposed Solution & Mathematical Intuition
We built **Model 3 (`M3_Hybrid_Dynamic_HMM_Bayes`)**:
1. **Sensor Debiasing Layer:** Calibrates every individual survey (`F1` vs `F2`, `audio` vs `camera`, `dawn/day/night`, noise/rain, active minutes) into an unbiased Bayes log-odds score—giving `0` false evidence when a sensor was off (`active_minutes = 0`).
2. **Ecological Memory (Hidden Markov Smoother):** Because species don't vanish and teleport at random across four waves (`W0..W3`), a Forward-Backward Markov model links `habitat_by_wave` stress (canopy loss, fragmentation) across waves to rescue poorly sampled visits in `NORTH` and filter noisy `F2` blips in `SOUTH`.
3. **Exact Budget Optimizer (MILP):** Uses integer linear programming (`scipy.optimize.milp`) on calibrated uncertainty + genuine local loss risk to pick the exact **20 optimal BLIND sites** costing **30/30 units** (`CENTRAL: 4`, `NORTH: 8`, `SOUTH: 8`).

## 4. Measured Impact (`5-Fold Site CV`, `2,400` CAL Cells)
- **31.14% lower Log Loss** (`0.408 -> 0.281`) and **36.71% lower Brier error** (`0.131 -> 0.083`) vs. Baseline.
- **+0.059 ROC-AUC jump** (`0.892 -> 0.951`) and **89.17% accuracy**.
- **71.52% reduction in Regional Trend Error** (`0.0526 -> 0.0150`): in `SOUTH`, Baseline wrongly predicted a `+12.1 pts` boom (`13.6 pts` error!), whereas `M3` measured `-0.5 pts` vs truth `-1.5 pts`.

## 5. Five Anticipated Judge Questions & Crisp Answers
1. **Q: How do we know you didn't leak BLIND targets or exploit `F2` region codes?**  
   *A:* `reference_occupancy.csv` only covers the 60 `CAL` sites; `BLIND` has zero labels locally. Cross-validation groups strictly by `site_id`, fits sensor calibrators and HMM parameters exclusively inside each training fold, and validates BLIND predictions as explicitly `UNEVALUATED_BLIND_PREDICTION`.
2. **Q: Why didn't pure HMM beat the hybrid ensemble on log loss?**  
   *A:* Our ablation proved why: 12 survey replicates at a site share correlated variance (e.g., abundance), so raw summed LLR makes pure HMM posteriors overconfident (`LogLoss=0.836` even though `TrendMAE=0.013`). Combining shrunken HMM smoothing (`weight=0.20`) with calibrated GBDT & temporal lag meta-calibration dropped `LogLoss` to `0.281`—beating every single component!
3. **Q: How did you treat `active_minutes == 0` outages?**  
   *A:* Never imputed as "zero species detected"! Outage replicates receive neutral likelihood ratio `LLR = 0.0`, while low operational effort raises downstream entropy so field auditors see higher uncertainty.
4. **Q: Is your 30-unit site selection guaranteed optimal?**  
   *A:* Yes—solved via exact 0-1 Mixed-Integer Linear Programming (`scipy.optimize.milp`) rather than a greedy heuristic, spending `30/30` units across `20` sites (`CENTRAL=4, NORTH=8, SOUTH=8`).
5. **Q: Can this run inside ECHOES's Render Free 512 MB production server?**  
   *A:* Yes! For Phase 14F, [dashboard_summary.json](file:///d:/ooty%20hacks/reports/ghost_population/dashboard_summary.json) is under `15 KB` and even loading the full estimator takes minimal RAM (`~150–210 MB`), never touching PyTorch/CUDA.

## 6. 60-Second Hackathon Pitch Script
> *"In wildlife conservation, noisy sensors don't just blur data—they invert reality. In Ooty Hacks' Ghost Population challenge, raw detections showed biodiversity crashing in NORTH and booming in SOUTH. Using Bayesian forensic auditing, we proved both trends were illusions: NORTH lost half its sensor battery time (`active_minutes`), while SOUTH rolled out Firmware F2 with 2.2x more false alarms—hiding real habitat collapse in CENTRAL. Our solution combines a firmware-debiased replicate Bayes sensor model, a 4-wave Forward-Backward Hidden Markov ecological smoother, and calibrated gradient boosting—evaluated under strict 5-fold site cross-validation. Compared to a baseline detector model, we slashed regional trend error by **71.5%**, cut Brier error by **36.7%**, and raised ROC-AUC to **0.951**—tracking CENTRAL's true loss within **0.05 percentage points**. Finally, our exact MILP optimizer invests a 30-unit audit budget across 20 highest-uncertainty blind sites so field biologists verify what is truly disappearing, not merely what stopped being heard."*
