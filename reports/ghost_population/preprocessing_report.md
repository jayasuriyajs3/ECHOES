# Ghost Population — Phase 14B Preprocessing Report

**Elapsed Time:** `2.091s`  
**Output Cache (Gitignored):** `ghost_population/cache/`  

## 1. Normalization & Deduplication Summary
| Table | Raw Rows | Duplicates Removed | Clean Rows |
|---|---:|---:|---:|
| `habitat_by_wave` | 492 | 12 | 480 |
| `surveys` | 5864 | 104 | 5760 |
| `detector_outputs` | 58637 | 1037 | 57600 |

## 2. Format Repair & Bounds Quarantining (Zero Blind Record Dropping)
- **String canonicalization:** Stripped whitespace and uppercased all IDs (`site_id`, `wave`, `survey_id`, `species_id`, `firmware`); reduced apparent `survey_id` join mismatches from `743` down to **`0`**.
- **Boolean & percentage score parsing:** Converted `'true'`/`'false'` -> `1.0`/`0.0` and `'XX.YY%'` -> `[0, 1]` decimals.
- **Quarantined out-of-range sentinel noise to `NaN`:**
  - `habitat_by_wave`: `{'canopy_fraction': 5, 'fragmentation': 0, 'disturbance_index': 5, 'water_availability': 6}`
  - `surveys`: `{'active_minutes': 35, 'noise_index': 37, 'obstruction_index': 39, 'rain_index': 35}`
  - `detector_outputs`: `{'model_score': 200, 'event_count': 138}`
- **Outage handling (`active_minutes == 0`):** `443` survey deployments are flagged as structural outages (`is_outage = True`) and excluded from naive detector score denominators rather than imputed as zeros.
- **Habitat missingness:** Imputed strictly within each site (`groupby('site_id').interpolate`) with baseline `initial_canopy` fallback and explicit `*_was_missing` indicator columns.

## 3. Engineered Matrices
- Replicate-level frame: `57600` rows x `46` columns.
- Site x Species x Wave panel: `4800` rows x `71` columns (`2,400 CAL` + `2,400 BLIND`).
