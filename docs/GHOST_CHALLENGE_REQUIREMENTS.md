# ECHOES Bonus Challenge Requirements — The Ghost Population

**Source Documents Inspected:**
- [PS2_THE_GHOST_POPULATION_Participant_Mission.pdf](file:///d:/ooty%20hacks/references/PS2_THE_GHOST_POPULATION_Participant_Mission.pdf) (1 page, MISSION 02 / 12TH-HOUR BONUS MISSION)
- [PS2_1.pdf](file:///d:/ooty%20hacks/references/PS2_1.pdf) (2 pages, Mission 02 — Beyond the Canopy platform specification)
- `datasets/ghost_challenge/` (6 CSV files, zero external README/sample submission included in archive)

---

## 1. Exact Problem Statement & Scientific Directive
> *"A new biodiversity monitoring campaign reveals contradictory ecological trends. Some forest regions appear to be losing species, while others report unexpected increases. However, the reliability and coverage of the observation systems have changed over time. Extend your existing biodiversity intelligence platform to identify genuine ecological changes and distinguish them from misleading observation patterns."*
>
> **Mission Directive:** *"Discover what is truly disappearing, not merely what is no longer being detected."*

## 2. Official Objectives & Constraints Matrix
| ID | Official Requirement | Source Clause | Implementation Artifact | Verification Method |
|---|---|---|---|---|
| **R1** | Analyse supplementary multi-source datasets & fix data inconsistencies | Mission Objectives #1 | `ghost_population/preprocessing/cleaner.py`, `scripts/ghost_preprocess.py` | Schema, dedup, bounds & orphan tests in `tests/ghost_population/` |
| **R2** | Estimate probability of species presence across all survey periods (`W0..W3`) | Mission Objectives #2 | `ghost_population/models/hmm_bayes.py`, `scripts/ghost_predict.py` | Calibrated posterior probability validation (`Brier`, `LogLoss`, `ECE`, `ROC-AUC`) on CAL site CV |
| **R3** | Distinguish genuine local species losses from misleading observation trends | Mission Objectives #3 & Directive | `ghost_population/models/hmm_bayes.py`, `ghost_population/evaluation/metrics.py` | Region-wave trajectory diagnosis (`CENTRAL` genuine loss vs `NORTH` ghost outage decline vs `SOUTH` `F2` phantom surge) |
| **R4** | Quantify uncertainty & identify high-priority regions for investigation | Mission Objectives #4 | Shannon entropy + bootstrap posterior SD in `ghost_population/models/hmm_bayes.py` | Uncertainty calibration & error analysis (`reports/ghost_population/error_analysis.md`) |
| **R5** | Optimise field-verification site selection within **30 resource units** & **>= 2 sites per region** | Mission Constraints #2 | Exact MILP solver in `ghost_population/optimization/site_selector.py` (`scipy.optimize.milp`) | Mathematical constraint tests verifying cost `<= 30`, each region count `>= 2`, binary selection |
| **R6** | Use CAL (`60` sites) for labelled development; keep BLIND (`60` sites) strictly label-independent | Mission Constraints #1 | Grouped `site_id` CV over CAL only; blind inference strictly via covariates & trained fold/CAL parameters | Leakage prevention unit tests + `CAL` vs `BLIND` partition assertions |
| **R7** | Offline execution & modular PS2 platform integration readiness | Mission Constraints #3 | Standalone `ghost_population/inference/service.py` + `docs/GHOST_POPULATION_API_CONTRACT.md` | Service contract tests & offline verification (zero internet / API keys required) |

## 3. Scoring Formula & Evaluation Scope Notice
- The official PDF briefing defines scientific objectives and hard operational constraints (`budget <= 30`, `>= 2 sites/region`, `CAL` vs `BLIND` separation), **without** prescribing an external hidden grading formula or fixed submission CSV filename.
- Accordingly, `ghost_population/evaluation/metrics.py` implements rigorous proper scoring rules appropriate for binary latent occupancy and calibrated ecological trends — **Log Loss (BCE)**, **Brier Score**, **Expected Calibration Error (ECE)**, **ROC-AUC**, **PR-AUC**, and **W0→W3 Population Trend Error / Genuine Loss F1** — under **strict 5-fold grouped-by-`site_id` cross-validation on CAL sites**.
- Blind predictions (`60` BLIND sites × `10` species × `4` waves = `2,400` rows, plus `60`-site regional optimization plan) are exported in clean, standardized CSV schemas under `submissions/ghost_population/` and are **explicitly marked unevaluated against hidden ground truth**.
