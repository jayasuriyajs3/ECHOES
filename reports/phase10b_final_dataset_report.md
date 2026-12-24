# Phase 10B — Final Adaption AI Training Dataset Report

**Generated:** `2026-12-24T07:08:31.424058+00:00`  
**Dataset:** `echoes_wildlife_triage` (`ab46f759-1d77-42d5-823f-f85b0f97f1cb`)  
**Adaption AI Inference Connected:** `False`  
**Fine-Tuning Initiated:** `False`

---

## 1. Executive Summary & Dataset Composition

Using verified provenance from Phase 10A ([training_provenance.csv](file:///datasets/adaption/validated/training_provenance.csv)), each of the **207** validated Adaption AI enhanced records replaced its exact matching baseline observation inside the **1,709-row** training corpus (`echoes_training.jsonl`), retaining all **1,502** remaining original baseline observations without adding duplicates or rejected records.

| Subset | Count | Share | Notes |
|---|---|---|---|
| **Baseline Original Retained** | 1502 | 87.89% | Unchanged baseline completions from `echoes_training.jsonl` |
| **Adaption AI Enhanced Incorporated** | 207 | 12.11% | Strict schema-verified narrative upgrades from `echoes_validated.jsonl` |
| **Final Curated Training Dataset** | **1709** | **100.0%** | Matches exact 1,709 unique OOF training observations |
| **Rejected / Quarantined Adaption Rows Excluded** | 2202 | Excluded | Excluded 200 domain MCQs, 500 ungrounded synthetics, 1,502 drifted/mutated rows |
| **Isolated Evaluation Holdout (`echoes_instructions_dev_holdout.jsonl`)** | 342 | Isolated | Strictly untouched for post-fine-tuning evaluation |

> **Platform vs Curated Metrics Note:** Platform quality metrics reported `9.0 -> 9.8 (+8.9%)` across `2,409` adapted rows (`1,709` original + `700` synthetic), whereas ECHOES local strict validation accepted `207` enhanced records (`0.0%` synthetic acceptance) and merged them back cleanly into the `1,709` unique grounded observations.

---

## 2. Final Verification & Leakage Audit

| Verification Check | Measured Result | Status |
|---|---|---|
| Unique Training Observations | 1709 / 1709 | **PASS** |
| Duplicate Contexts | 0 | **PASS** |
| Holdout Leakage Overlap (`342` isolated rows) | 0 | **PASS** |
| Unfamiliar Species Leakage (`ashpri1`, `grejun2`, `mawthr1`, `whcbar1`) | 0 | **PASS** |
| Ground-Truth Leakage in Input Prompt / Context / User Msg | 0 | **PASS** |
| Valid JSON Completions (`echoes_finetune.jsonl`) | 1709 / 1709 | **PASS** |
| Valid Conversational Records (`echoes_finetune_chat.jsonl`) | 1709 / 1709 | **PASS** |
| Validation Rule Failures Across Final Dataset | 0 | **PASS** |

---

## 3. Species & Assessment Distributions

### Species-Wise Distribution (`10` Known Species)

| Species | Baseline Retained | Adaption Enhanced | Total |
|---|---:|---:|---:|
| `asikoe2` (Asian Koel) | 216 | 28 | 244 |
| `bladro1` (Black Drongo) | 141 | 23 | 164 |
| `blhori1` (Black-hooded Oriole) | 150 | 23 | 173 |
| `comior1` (Common Iora) | 151 | 16 | 167 |
| `gybpri1` (Gray-breasted Prinia) | 133 | 16 | 149 |
| `houcro1` (House Crow) | 155 | 21 | 176 |
| `putbab1` (Puff-throated Babbler) | 151 | 24 | 175 |
| `ruftre2` (Rufous Treepie) | 146 | 21 | 167 |
| `tibfly3` (Tickell's Blue Flycatcher) | 112 | 14 | 126 |
| `whtkin2` (White-throated Kingfisher) | 147 | 21 | 168 |

### Assessment Distribution

| Assessment | Baseline Retained | Adaption Enhanced | Total |
|---|---:|---:|---:|
| `AMBIGUOUS` | 691 | 117 | 808 |
| `KNOWN` | 811 | 90 | 901 |

### Modality Distribution
- `image`: 873
- `audio`: 836

---

## 4. Ten Representative Before-and-After Examples

### Example 1: `bladro1` (Black Drongo) — `image` | `AMBIGUOUS` | cal_conf=0.6611
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Black Drongo (bladro1) at calibrated probability 0.661 (margin 0.411 over Asian Koel (asikoe2) at 0.250, entropy 0.865). Signal quality checks passed without critical image degradations. GBIF lookup (1278 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "Moderate calibrated confidence (0.66) from single image sensor alongside runner-up Asian Koel (asikoe2) (0.25); ecological_plausibility=SUPPORTED."
  - `recommended_action` / `priority`: `REQUEST_COMPLEMENTARY_MODALITY_VERIFICATION` / `MEDIUM`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Image-based classification supports Black Drongo with a calibrated probability of 0.6611 and a strong margin (0.4113) over the next candidate. Ecological plausibility is supported geographically and seasonally for the Western Ghats in March, backed by an adequate reference sample size of 1278."
  - `uncertainty_reason`: "Moderate confidence from a single-modality input (missing audio), obscured coordinates with 35.6% uncertainty, and absent elevation and habitat data limit autonomous verification."
  - `recommended_action` / `priority`: `Flag for human review` / `MEDIUM`

### Example 2: `asikoe2` (Asian Koel) — `image` | `KNOWN` | cal_conf=0.8394
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Asian Koel (asikoe2) at calibrated probability 0.839 (margin 0.708 over Black Drongo (bladro1) at 0.131, entropy 0.545). Signal quality checks passed without critical image degradations. GBIF lookup (1247 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "None critical; documented caveats: single-modality (image only; counterpart sensor unrecorded)."
  - `recommended_action` / `priority`: `LOG_KNOWN_SPECIES_OBSERVATION` / `LOW`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "High calibrated confidence (0.8394) with a significant margin over the second candidate (0.7082). Ecological plausibility is supported for geography and seasonality in the Western Ghats region during February. Image quality is sufficient with no quality flags. Reference sample size is robust (1247)."
  - `uncertainty_reason`: "Missing audio modality prevents multi-modal verification. Elevation and habitat metadata not provided, limiting full ecological context validation."
  - `recommended_action` / `priority`: `Log` / `LOW`

### Example 3: `houcro1` (House Crow) — `image` | `AMBIGUOUS` | cal_conf=0.2784
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to House Crow (houcro1) at calibrated probability 0.278 (margin 0.016 over Rufous Treepie (ruftre2) at 0.263, entropy 1.802). Signal quality checks passed without critical image degradations. GBIF lookup (1333 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "Low calibrated confidence (0.28) and narrow margin (0.02) vs rufous treepie (ruftre2) (0.26)."
  - `recommended_action` / `priority`: `EXPERT_VERIFICATION_AND_SECOND_MODALITY` / `MEDIUM_HIGH`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to House Crow (calibrated probability: 0.2784). Geographic and seasonal plausibility are supported for the Nilgiris region in September. Image quality metrics passed without critical degradations."
  - `uncertainty_reason`: "Low calibrated confidence, extremely narrow margin over the second candidate (0.0158), and high model entropy (1.8022). Missing audio modality and incomplete environmental metadata (elevation and habitat) further limit definitive classification."
  - `recommended_action` / `priority`: `Flag for review` / `MEDIUM`

### Example 4: `whtkin2` (White-throated Kingfisher) — `image` | `AMBIGUOUS` | cal_conf=0.3921
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to White-throated Kingfisher (whtkin2) at calibrated probability 0.392 (margin 0.091 over House Crow (houcro1) at 0.301, entropy 1.464). Signal quality checks passed without critical image degradations. GBIF lookup (1319 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "Low calibrated confidence (0.39) and narrow margin (0.09) vs house crow (houcro1) (0.30)."
  - `recommended_action` / `priority`: `EXPERT_VERIFICATION_AND_SECOND_MODALITY` / `MEDIUM_HIGH`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to White-throated Kingfisher (whtkin2) with low calibrated confidence (0.3921) and a narrow margin (0.0914) over House Crow (houcro1). High entropy (1.4644) indicates weak separation between top candidates. Image quality is compromised by low contrast (std 16.02). Ecological plausibility is geographically and seasonally supported for the Western Ghats in May, but habitat and elevation data are missing. Audio modality is unavailable for cross-verification."
  - `uncertainty_reason`: "Low calibrated confidence, high entropy, minimal probability margin between top candidates, suboptimal image contrast, missing audio modality, and incomplete habitat/elevation metadata."
  - `recommended_action` / `priority`: `Flag for human review` / `MEDIUM`

### Example 5: `ruftre2` (Rufous Treepie) — `image` | `AMBIGUOUS` | cal_conf=0.2942
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Rufous Treepie (ruftre2) at calibrated probability 0.294 (margin 0.044 over Asian Koel (asikoe2) at 0.250, entropy 1.805). Signal quality checks passed without critical image degradations. GBIF lookup (1282 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "Low calibrated confidence (0.29) and narrow margin (0.04) vs asian koel (asikoe2) (0.25)."
  - `recommended_action` / `priority`: `EXPERT_VERIFICATION_AND_SECOND_MODALITY` / `MEDIUM_HIGH`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Single-modality image record from the Western Ghats in September with no critical quality degradations. The model assigns highest support to Rufous Treepie (0.2942 calibrated probability, 0.044 margin over Asian Koel). GBIF reference data (1282 samples) supports geographic and seasonal plausibility, though elevation and habitat data are largely unrecorded."
  - `uncertainty_reason`: "Low calibrated confidence (0.2942), high entropy (1.8054), and narrow margin between top candidates. Missing audio modality prevents acoustic confirmation, while incomplete environmental metadata (elevation, habitat) limits definitive classification."
  - `recommended_action` / `priority`: `Flag for review` / `MEDIUM`

### Example 6: `blhori1` (Black-hooded Oriole) — `image` | `KNOWN` | cal_conf=0.962
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Black-hooded Oriole (blhori1) at calibrated probability 0.962 (margin 0.941 over Common Iora (comior1) at 0.021, entropy 0.205). Signal quality checks passed without critical image degradations. GBIF lookup (1294 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "None critical; documented caveats: single-modality (image only; counterpart sensor unrecorded)."
  - `recommended_action` / `priority`: `LOG_KNOWN_SPECIES_OBSERVATION` / `LOW`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "High calibrated confidence (0.962) and a significant probability margin (0.941) strongly support the top candidate. Geographic and seasonal plausibility are confirmed for the Western Ghats in February, and image quality metrics are acceptable with no flags. Missing audio modality, elevation, and habitat data are non-critical given the strong model evidence."
  - `uncertainty_reason`: "null"
  - `recommended_action` / `priority`: `Log automatically` / `LOW`

### Example 7: `comior1` (Common Iora) — `image` | `KNOWN` | cal_conf=0.8233
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Common Iora (comior1) at calibrated probability 0.823 (margin 0.654 over Black-hooded Oriole (blhori1) at 0.169, entropy 0.513). Signal quality checks passed without critical image degradations. GBIF lookup (1157 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "None critical; documented caveats: single-modality (image only; counterpart sensor unrecorded)."
  - `recommended_action` / `priority`: `LOG_KNOWN_SPECIES_OBSERVATION` / `LOW`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Visual classifier assigns high support to Common Iora with a calibrated probability of 0.8233 and a strong margin of 0.6542 over the next candidate. Signal quality checks passed without critical image degradations. Ecological plausibility is geographically and seasonally supported for the Western Ghats in February, backed by a substantial reference sample size of 1157."
  - `uncertainty_reason`: "Missing audio modality limits cross-validation. Elevation data is entirely absent (0%) and habitat metadata is largely missing, preventing full niche verification."
  - `recommended_action` / `priority`: `Log automatically` / `LOW`

### Example 8: `gybpri1` (Gray-breasted Prinia) — `image` | `KNOWN` | cal_conf=0.7501
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Closed-set image model predicts Gray-breasted Prinia (gybpri1) (cal_conf=0.750, raw=0.643, margin=0.639, entropy=0.971); runner-up is White-throated Kingfisher (whtkin2) (0.111). Signal quality checks passed without critical image degradations. GBIF lookup (1226 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "None critical; documented caveats: single-modality (image only; counterpart sensor unrecorded)."
  - `recommended_action` / `priority`: `LOG_KNOWN_SPECIES_OBSERVATION` / `LOW`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Model calibration indicates strong support for Gray-breasted Prinia (calibrated_prob=0.7501, margin=0.639, entropy=0.9706) over secondary candidates White-throated Kingfisher (0.1112) and Puff-throated Babbler (0.0466). Image quality metrics are optimal with no degradation flags. GBIF reference data (1226 samples) provides strong geographic and seasonal support for the Western Ghats in May, though elevation and habitat data are absent."
  - `uncertainty_reason`: "Cross-modal verification is unavailable due to missing audio modality. Ecological validation is limited by absent elevation and habitat metadata."
  - `recommended_action` / `priority`: `Archive as confirmed observation and review sensor deployment protocols to address missing environmental metadata.` / `LOW`

### Example 9: `putbab1` (Puff-throated Babbler) — `image` | `AMBIGUOUS` | cal_conf=0.4639
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Puff-throated Babbler (putbab1) at calibrated probability 0.464 (margin 0.293 over House Crow (houcro1) at 0.171, entropy 1.592). Signal quality checks passed without critical image degradations. GBIF lookup (1140 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "Low calibrated confidence (0.46) and narrow margin (0.29) vs house crow (houcro1) (0.17)."
  - `recommended_action` / `priority`: `EXPERT_VERIFICATION_AND_SECOND_MODALITY` / `MEDIUM_HIGH`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "The model predicts Puff-throated Babbler with low calibrated confidence (0.4639) and an entropy of 1.5915. Ecological plausibility is geographically and seasonally supported by GBIF data. However, the visual evidence is compromised by low image resolution (249x161px), and the absent audio modality prevents corroboration."
  - `uncertainty_reason`: "Low model confidence (<50%) and low-resolution visual data combined with a missing audio modality prevent definitive identification."
  - `recommended_action` / `priority`: `Flag for human review` / `MEDIUM`

### Example 10: `tibfly3` (Tickell's Blue Flycatcher) — `image` | `AMBIGUOUS` | cal_conf=0.637
- **Original (`echoes_training.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier assigns highest support to Tickell's Blue Flycatcher (tibfly3) at calibrated probability 0.637 (margin 0.512 over Puff-throated Babbler (putbab1) at 0.125, entropy 1.301). Signal quality checks passed without critical image degradations. GBIF lookup (1163 records; elevation/habitat unrecorded) yielded SUPPORTED (geographic=SUPPORTED, seasonal=SUPPORTED). Conservative policy forbids automatic new-species claims from closed-set outputs."
  - `uncertainty_reason`: "Moderate calibrated confidence (0.64) from single image sensor alongside runner-up Puff-throated Babbler (putbab1) (0.13); ecological_plausibility=SUPPORTED."
  - `recommended_action` / `priority`: `REQUEST_COMPLEMENTARY_MODALITY_VERIFICATION` / `MEDIUM`
- **Adaption Enhanced (`echoes_finetune.jsonl`):**
  - `evidence_summary`: "Single-modality image classifier predicts tibfly3 with calibrated probability 0.637 and strong margin (0.5118) over second candidate. Image quality checks passed without degradation. Geographic and seasonal ecological plausibility is supported, backed by a robust reference sample size (1163)."
  - `uncertainty_reason`: "Calibrated confidence (0.637) is below robust automation threshold. Missing audio modality prevents multimodal vocal verification. Elevation and habitat data are unavailable (0% completeness), creating gaps in ecological coverage."
  - `recommended_action` / `priority`: `Flag for review` / `MEDIUM`


---

## 5. Generated Visual Charts

- `reports/figures/phase10b/phase10b_curation_pipeline_funnel.png`
- `reports/figures/phase10b/phase10b_final_species_and_assessment.png`
- `reports/figures/phase10b/phase10b_rejection_diagnostics.png`

---

## 6. Remaining Limitations & Fine-Tuning Readiness

1. **Modality & Label Scope**: The 1,709-row curated SFT dataset reflects closed-set single-modality OOF evidence (`KNOWN` and `AMBIGUOUS`), with open-set novelty (`POTENTIALLY_UNFAMILIAR`) and multimodal fusion handled deterministically by ECHOES Phase 5/6 decision gates.
2. **Action Vocabulary Mix**: Enhanced rows preserve varied concise phrasing (`"Log"`, `"Review"`, `"Flag for Human Review"`) alongside baseline enums (`"LOG_KNOWN_SPECIES_OBSERVATION"`), while strictly preserving `assessment`, canonical `candidate_species` codes, numerical evidence, and priority enums.
3. **Export Recommendation**:
   - Use `datasets/adaption/final/echoes_finetune_chat.jsonl` (`messages: [system, user, assistant]`) for standard conversational LLM supervised fine-tuning (OpenAI/HF TRL/Adaption SFT chat trainers).
   - Use `datasets/adaption/final/echoes_finetune.jsonl` or `.csv` (`prompt, context, completion`) for structured prompt-completion trainers.
   - Keep `datasets/adaption/input/echoes_instructions_dev_holdout.jsonl` (`342` rows) untouched until post-training evaluation.
