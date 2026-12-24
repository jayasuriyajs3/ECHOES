"""Phase 14A — Official Requirement & Dataset Audit runner for The Ghost Population."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config, load_raw_tables
from ghost_population.datasets.schema import TABLE_SCHEMAS
from ghost_population.datasets.validator import audit_all_anomalies, build_file_inventory


def build_data_dictionary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    col_notes = {
        ("sites", "site_id"): "Unique monitoring site identifier (SITE-001 to SITE-120)",
        ("sites", "region"): "Forest region (CENTRAL, NORTH, SOUTH)",
        ("sites", "elevation_m"): "Site elevation in meters above sea level",
        ("sites", "initial_canopy"): "Baseline canopy cover fraction [0,1]",
        ("sites", "initial_isolation"): "Baseline habitat isolation index [0,1]",
        ("sites", "audit_cost"): "Field-verification resource units required to audit site",
        ("species", "species_id"): "Species code (SP01 to SP10)",
        ("species", "guild"): "Ecological guild (canopy_bird, understory_bird, ground_mammal, nocturnal_mammal, amphibian)",
        ("species", "audio_suitability"): "Relative acoustic detectability suitability [0,1]",
        ("species", "camera_suitability"): "Relative camera-trap detectability suitability [0,1]",
        ("species", "conservation_weight"): "Conservation priority weight (1–4)",
        ("habitat_by_wave", "site_id"): "Foreign key to sites.site_id",
        ("habitat_by_wave", "wave"): "Monitoring wave period (W0, W1, W2, W3)",
        ("habitat_by_wave", "canopy_fraction"): "Wave-specific canopy fraction [0,1] (contains out-of-range sentinel noise)",
        ("habitat_by_wave", "fragmentation"): "Wave-specific landscape fragmentation [0,1]",
        ("habitat_by_wave", "disturbance_index"): "Wave-specific anthropogenic/edge disturbance [0,1]",
        ("habitat_by_wave", "water_availability"): "Wave-specific hydrological availability [0,1]",
        ("surveys", "survey_id"): "Unique replicate survey ID (SITE-XXX-WY-VZZ)",
        ("surveys", "site_id"): "Foreign key to sites.site_id",
        ("surveys", "wave"): "Survey wave (W0..W3)",
        ("surveys", "replicate"): "Within-wave replicate index (1..12)",
        ("surveys", "modality"): "Autonomous sensor modality (audio or camera)",
        ("surveys", "scheduled_minutes"): "Planned monitoring duration in minutes (60 or 240)",
        ("surveys", "active_minutes"): "Actual operational sensor duration (0 indicates failure/outage)",
        ("surveys", "noise_index"): "Ambient acoustic/background noise level [0,1]",
        ("surveys", "obstruction_index"): "Visual/physical occlusion level [0,1]",
        ("surveys", "rain_index"): "Rainfall interference severity [0,1]",
        ("surveys", "firmware"): "Detector firmware release (F1 baseline, F2 W2–W3 rollout)",
        ("surveys", "time_of_day"): "Diel window (dawn, day, night)",
        ("detector_outputs", "survey_id"): "Foreign key to surveys.survey_id",
        ("detector_outputs", "species_id"): "Foreign key to species.species_id",
        ("detector_outputs", "reported_detection"): "Binary detector alert (contains 0/1 and 'false'/'true'; NaN during outages)",
        ("detector_outputs", "model_score"): "Continuous raw classifier confidence (contains '%' strings & out-of-bounds noise)",
        ("detector_outputs", "event_count"): "Detected event triggers per replicate (contains negative sentinels)",
        ("reference_occupancy", "site_id"): "CAL site identifier (60 sites only)",
        ("reference_occupancy", "species_id"): "Target species identifier (SP01..SP10)",
        ("reference_occupancy", "wave"): "Wave period (W0..W3)",
        ("reference_occupancy", "occupied"): "True latent species occupancy (0 or 1; withheld for BLIND sites)",
    }
    rows = []
    for tname, df in tables.items():
        spec = TABLE_SCHEMAS[tname]
        for col in df.columns:
            rows.append(
                {
                    "table": tname,
                    "column": col,
                    "raw_dtype": str(df[col].dtype),
                    "is_primary_key": col in spec.primary_key,
                    "non_null_count": int(df[col].notna().sum()),
                    "null_count": int(df[col].isna().sum()),
                    "unique_raw_count": int(df[col].nunique(dropna=True)),
                    "description": col_notes.get((tname, col), ""),
                }
            )
    return pd.DataFrame(rows)


def write_requirements_doc(summary: dict) -> None:
    p = PROJECT_ROOT / "docs" / "GHOST_CHALLENGE_REQUIREMENTS.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    part = summary["partitions"]
    doc = f"""# ECHOES Bonus Challenge Requirements — The Ghost Population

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
| **R6** | Use CAL (`{part['cal_sites_count']}` sites) for labelled development; keep BLIND (`{part['blind_sites_count']}` sites) strictly label-independent | Mission Constraints #1 | Grouped `site_id` CV over CAL only; blind inference strictly via covariates & trained fold/CAL parameters | Leakage prevention unit tests + `CAL` vs `BLIND` partition assertions |
| **R7** | Offline execution & modular PS2 platform integration readiness | Mission Constraints #3 | Standalone `ghost_population/inference/service.py` + `docs/GHOST_POPULATION_API_CONTRACT.md` | Service contract tests & offline verification (zero internet / API keys required) |

## 3. Scoring Formula & Evaluation Scope Notice
- The official PDF briefing defines scientific objectives and hard operational constraints (`budget <= 30`, `>= 2 sites/region`, `CAL` vs `BLIND` separation), **without** prescribing an external hidden grading formula or fixed submission CSV filename.
- Accordingly, `ghost_population/evaluation/metrics.py` implements rigorous proper scoring rules appropriate for binary latent occupancy and calibrated ecological trends — **Log Loss (BCE)**, **Brier Score**, **Expected Calibration Error (ECE)**, **ROC-AUC**, **PR-AUC**, and **W0→W3 Population Trend Error / Genuine Loss F1** — under **strict 5-fold grouped-by-`site_id` cross-validation on CAL sites**.
- Blind predictions (`60` BLIND sites × `10` species × `4` waves = `2,400` rows, plus `60`-site regional optimization plan) are exported in clean, standardized CSV schemas under `submissions/ghost_population/` and are **explicitly marked unevaluated against hidden ground truth**.
"""
    p.write_text(doc, encoding="utf-8")


def write_dataset_audit_md(summary: dict, inv: pd.DataFrame) -> None:
    p = PROJECT_ROOT / "reports" / "ghost_population" / "dataset_audit.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    an = summary["anomalies"]
    part = summary["partitions"]
    hab = an["habitat_by_wave"]
    surv = an["surveys"]
    det = an["detector_outputs"]

    total_kb = round(float(inv["size_kb"].sum()), 2)
    text = f"""# Ghost Population — Phase 14A Forensic Dataset Audit

**Dataset Location:** `datasets/ghost_challenge/` (`{len(inv)}` CSV files, `{total_kb:.2f} KB` total)  
**Sites:** `{part['total_sites']}` total (`{part['cal_sites_count']} CAL` labelled, `{part['blind_sites_count']} BLIND` unlabelled) balanced symmetrically: **20 CAL + 20 BLIND sites per region (`CENTRAL`, `NORTH`, `SOUTH`)**.  
**Species & Waves:** `{part['species_count']}` species (`SP01`–`SP10`) across `{len(part['waves'])}` survey waves (`W0`, `W1`, `W2`, `W3`).  
**Total Audit Cost Pool:** `{part['audit_cost_total']}` units (`CAL={part['audit_cost_cal']}`, `BLIND={part['audit_cost_blind']}`).

---

## 1. File Inventory & Partitions
| File | Rows | Cols | Size (KB) | Role |
|---|---:|---:|---:|---|
""" + "\n".join(
        f"| `{r['relative_path']}` | {r['row_count']} | {r['column_count']} | {r['size_kb']} | {r['partition_role']} |"
        for _, r in inv.iterrows()
    ) + f"""

---

## 2. Critical Data Inconsistencies & Quality Defects Discovered
1. **Duplicate Rows (Formatting-Masked Exact Duplicates):**
   - `habitat_by_wave.csv`: `{hab['raw_rows']}` rows -> `{hab['exact_duplicates']}` exact (`{hab['normalized_key_duplicates']}` normalized `(site_id, wave)` duplicates) -> cleanly reduces to **`480`** (`120 × 4`).
   - `surveys.csv`: `{surv['raw_rows']}` rows -> `{surv['exact_duplicates']}` duplicates (`survey_id` uniqueness) -> cleanly reduces to **`5,760`** (`120 × 4 × 12`).
   - `detector_outputs.csv`: `{det['raw_rows']}` rows -> `{det['exact_duplicates']}` duplicates (`(survey_id, species_id)` uniqueness) -> cleanly reduces to **`57,600`** (`5,760 × 10`).
2. **String Whitespace & Casing Drift:**
   - `{det['survey_id_raw_mismatch_count']}` detector `survey_id` keys fail naive join due to lowercase/whitespace (e.g., `'site-088-w0-v07'`, `' SITE-063-W3-V11 '`), dropping to **`{det['survey_id_normalized_orphan_count']}`** true orphans after normalization!
   - `{surv['wave_format_issues'] + surv['modality_format_issues'] + surv['firmware_format_issues'] + surv['time_of_day_format_issues']}` format anomalies in `surveys` + `{det['species_id_format_issues']}` in `detector_outputs`.
   - `{det['reported_detection_boolean_strings']}` rows use `'true'`/`'false'` instead of `'1'`/`'0'`.
   - `{det['model_score_percentage_strings']}` rows store `model_score` as percentage strings (e.g. `'19.93%'`) requiring `/100.0` rescaling.
3. **Sensor Outages & Out-of-Bounds Corrupted Values:**
   - `surveys.active_minutes == 0` on `{surv['out_of_bounds_and_zero_effort']['active_minutes_zero']}` surveys (sensor outages concentrated in `NORTH` W2–W3 at `14–19%`), creating `{det['missing_values']['reported_detection']}` structural `NaN` detector outputs (`4,430` zero-active + `268` missing active detector payloads).
   - Corrupt sentinel values outside `[0,1]`: negative (`-0.25` / `-0.12` / `-1.0`) and over-1 (`1.27` / `1.14`) across habitat indices (`{sum(hab['out_of_unit_bounds'].values())}` cells), survey indices (`{surv['out_of_bounds_and_zero_effort']['noise_index_oob'] + surv['out_of_bounds_and_zero_effort']['obstruction_index_oob'] + surv['out_of_bounds_and_zero_effort']['rain_index_oob']}` cells), `active_minutes` (`{surv['out_of_bounds_and_zero_effort']['active_minutes_negative']}` negative, `{surv['out_of_bounds_and_zero_effort']['active_minutes_exceeds_scheduled']}` > scheduled), `model_score` (`{det['model_score_oob']}`), and `event_count` (`{det['event_count_negative']}` negative).

---

## 3. Core Scientific Finding from CAL Ground Truth (`2,400` Rows)
- **Overall CAL occupancy:** `{summary['cal_ground_truth_summary']['overall_occupancy_rate'] * 100:.2f}%`
- **NORTH (Ghost Decline):** Sampling effort collapsed in `W2–W3` (`effort_frac ~0.72 -> 0.35`, zero-active outages `~4% -> ~15%`, noise rose), causing naive reported detections to fall sharply while true occupancy dropped modestly (`0.500 -> 0.455`).
- **SOUTH (Phantom Surge):** Firmware rolled out **100% `F2`** in `W2–W3` (`F2` false-positive rate `~8.8%` vs `F1` `~3.8%`), causing naive detection rate to **rise** (`0.176 -> 0.232`) despite true occupancy dipping (`0.540 -> 0.525`).
- **CENTRAL (Genuine Ecological Loss):** True canopy decline, rising fragmentation, and rising disturbance caused real occupancy losses (`0.510 -> 0.415`), amplified mildly by effort reduction.
"""
    p.write_text(text, encoding="utf-8")


def main() -> int:
    cfg = load_ghost_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    tables = load_raw_tables(raw_dir)
    inv = build_file_inventory(raw_dir, tables)
    dd = build_data_dictionary(tables)
    summary = audit_all_anomalies(tables)

    inv.to_csv(reports_dir / "file_inventory.csv", index=False)
    dd.to_csv(reports_dir / "data_dictionary.csv", index=False)
    (reports_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_requirements_doc(summary)
    write_dataset_audit_md(summary, inv)
    print("PHASE14A_AUDIT_COMPLETE", reports_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
