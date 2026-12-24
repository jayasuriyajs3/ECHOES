"""Phase 14B — Run deterministic Ghost Population preprocessing and cache clean tables."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config, load_raw_tables
from ghost_population.preprocessing.cleaner import clean_ghost_tables
from ghost_population.preprocessing.features import build_replicate_frame, build_site_wave_panel


def main() -> int:
    t0 = time.perf_counter()
    cfg = load_ghost_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    tables = load_raw_tables(raw_dir)
    cleaned = clean_ghost_tables(tables)
    rep_df = build_replicate_frame(cleaned)
    panel_df = build_site_wave_panel(cleaned, rep_df)

    # Save cleaned outputs inside gitignored ghost_population/cache/
    cleaned.sites.to_parquet(cache_dir / "sites_clean.parquet", index=False) if _has_pyarrow() else None
    cleaned.sites.to_pickle(cache_dir / "sites_clean.pkl")
    cleaned.species.to_pickle(cache_dir / "species_clean.pkl")
    cleaned.habitat_by_wave.to_pickle(cache_dir / "habitat_clean.pkl")
    cleaned.surveys.to_pickle(cache_dir / "surveys_clean.pkl")
    cleaned.detector_outputs.to_pickle(cache_dir / "detector_clean.pkl")
    cleaned.reference_occupancy.to_pickle(cache_dir / "reference_occupancy_clean.pkl")
    rep_df.to_pickle(cache_dir / "replicate_features.pkl")
    panel_df.to_pickle(cache_dir / "site_wave_panel.pkl")

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        **cleaned.report,
        "replicate_feature_shape": [int(rep_df.shape[0]), int(rep_df.shape[1])],
        "site_wave_panel_shape": [int(panel_df.shape[0]), int(panel_df.shape[1])],
        "cal_panel_rows": int((panel_df["partition"] == "CAL").sum()),
        "blind_panel_rows": int((panel_df["partition"] == "BLIND").sum()),
        "elapsed_seconds": elapsed,
    }
    (reports_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = f"""# Ghost Population — Phase 14B Preprocessing Report

**Elapsed Time:** `{elapsed}s`  
**Output Cache (Gitignored):** `ghost_population/cache/`  

## 1. Normalization & Deduplication Summary
| Table | Raw Rows | Duplicates Removed | Clean Rows |
|---|---:|---:|---:|
| `habitat_by_wave` | {cleaned.report['rows_before_dedup']['habitat_by_wave']} | {cleaned.report['duplicates_removed']['habitat_by_wave']} | {cleaned.report['rows_after_dedup']['habitat_by_wave']} |
| `surveys` | {cleaned.report['rows_before_dedup']['surveys']} | {cleaned.report['duplicates_removed']['surveys']} | {cleaned.report['rows_after_dedup']['surveys']} |
| `detector_outputs` | {cleaned.report['rows_before_dedup']['detector_outputs']} | {cleaned.report['duplicates_removed']['detector_outputs']} | {cleaned.report['rows_after_dedup']['detector_outputs']} |

## 2. Format Repair & Bounds Quarantining (Zero Blind Record Dropping)
- **String canonicalization:** Stripped whitespace and uppercased all IDs (`site_id`, `wave`, `survey_id`, `species_id`, `firmware`); reduced apparent `survey_id` join mismatches from `743` down to **`{cleaned.report['orphan_detector_rows_after_normalization']}`**.
- **Boolean & percentage score parsing:** Converted `'true'`/`'false'` -> `1.0`/`0.0` and `'XX.YY%'` -> `[0, 1]` decimals.
- **Quarantined out-of-range sentinel noise to `NaN`:**
  - `habitat_by_wave`: `{cleaned.report['oob_quarantined_to_nan']['habitat_by_wave']}`
  - `surveys`: `{cleaned.report['oob_quarantined_to_nan']['surveys']}`
  - `detector_outputs`: `{cleaned.report['oob_quarantined_to_nan']['detector_outputs']}`
- **Outage handling (`active_minutes == 0`):** `{cleaned.report['structural_outage_surveys']}` survey deployments are flagged as structural outages (`is_outage = True`) and excluded from naive detector score denominators rather than imputed as zeros.
- **Habitat missingness:** Imputed strictly within each site (`groupby('site_id').interpolate`) with baseline `initial_canopy` fallback and explicit `*_was_missing` indicator columns.

## 3. Engineered Matrices
- Replicate-level frame: `{rep_df.shape[0]}` rows x `{rep_df.shape[1]}` columns.
- Site x Species x Wave panel: `{panel_df.shape[0]}` rows x `{panel_df.shape[1]}` columns (`2,400 CAL` + `2,400 BLIND`).
"""
    (reports_dir / "preprocessing_report.md").write_text(md, encoding="utf-8")
    print("PHASE14B_PREPROCESS_COMPLETE", summary["site_wave_panel_shape"])
    return 0


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
