# Ghost Population — Phase 14A Forensic Dataset Audit

**Dataset Location:** `datasets/ghost_challenge/` (`6` CSV files, `2311.34 KB` total)  
**Sites:** `120` total (`60 CAL` labelled, `60 BLIND` unlabelled) balanced symmetrically: **20 CAL + 20 BLIND sites per region (`CENTRAL`, `NORTH`, `SOUTH`)**.  
**Species & Waves:** `10` species (`SP01`–`SP10`) across `4` survey waves (`W0`, `W1`, `W2`, `W3`).  
**Total Audit Cost Pool:** `373` units (`CAL=192`, `BLIND=181`).

---

## 1. File Inventory & Partitions
| File | Rows | Cols | Size (KB) | Role |
|---|---:|---:|---:|---|
| `detector_outputs.csv` | 58637 | 5 | 1840.99 | CAL_AND_BLIND |
| `habitat_by_wave.csv` | 492 | 6 | 17.41 | CAL_AND_BLIND |
| `reference_occupancy.csv` | 2400 | 4 | 46.91 | CAL_LABELS_ONLY |
| `sites.csv` | 120 | 6 | 4.2 | STATIC_SHARED |
| `species.csv` | 10 | 5 | 0.4 | STATIC_SHARED |
| `surveys.csv` | 5864 | 12 | 401.43 | CAL_AND_BLIND |

---

## 2. Critical Data Inconsistencies & Quality Defects Discovered
1. **Duplicate Rows (Formatting-Masked Exact Duplicates):**
   - `habitat_by_wave.csv`: `492` rows -> `12` exact (`12` normalized `(site_id, wave)` duplicates) -> cleanly reduces to **`480`** (`120 × 4`).
   - `surveys.csv`: `5864` rows -> `104` duplicates (`survey_id` uniqueness) -> cleanly reduces to **`5,760`** (`120 × 4 × 12`).
   - `detector_outputs.csv`: `58637` rows -> `1037` duplicates (`(survey_id, species_id)` uniqueness) -> cleanly reduces to **`57,600`** (`5,760 × 10`).
2. **String Whitespace & Casing Drift:**
   - `1652` detector `survey_id` keys fail naive join due to lowercase/whitespace (e.g., `'site-088-w0-v07'`, `' SITE-063-W3-V11 '`), dropping to **`0`** true orphans after normalization!
   - `345` format anomalies in `surveys` + `728` in `detector_outputs`.
   - `213` rows use `'true'`/`'false'` instead of `'1'`/`'0'`.
   - `263` rows store `model_score` as percentage strings (e.g. `'19.93%'`) requiring `/100.0` rescaling.
3. **Sensor Outages & Out-of-Bounds Corrupted Values:**
   - `surveys.active_minutes == 0` on `451` surveys (sensor outages concentrated in `NORTH` W2–W3 at `14–19%`), creating `4799` structural `NaN` detector outputs (`4,430` zero-active + `268` missing active detector payloads).
   - Corrupt sentinel values outside `[0,1]`: negative (`-0.25` / `-0.12` / `-1.0`) and over-1 (`1.27` / `1.14`) across habitat indices (`16` cells), survey indices (`111` cells), `active_minutes` (`19` negative, `16` > scheduled), `model_score` (`200`), and `event_count` (`138` negative).

---

## 3. Core Scientific Finding from CAL Ground Truth (`2,400` Rows)
- **Overall CAL occupancy:** `49.71%`
- **NORTH (Ghost Decline):** Sampling effort collapsed in `W2–W3` (`effort_frac ~0.72 -> 0.35`, zero-active outages `~4% -> ~15%`, noise rose), causing naive reported detections to fall sharply while true occupancy dropped modestly (`0.500 -> 0.455`).
- **SOUTH (Phantom Surge):** Firmware rolled out **100% `F2`** in `W2–W3` (`F2` false-positive rate `~8.8%` vs `F1` `~3.8%`), causing naive detection rate to **rise** (`0.176 -> 0.232`) despite true occupancy dipping (`0.540 -> 0.525`).
- **CENTRAL (Genuine Ecological Loss):** True canopy decline, rising fragmentation, and rising disturbance caused real occupancy losses (`0.510 -> 0.415`), amplified mildly by effort reduction.
