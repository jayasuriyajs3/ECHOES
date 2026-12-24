# Phase 10A — Adaption AI Dataset Validation Report

**Generated:** `2026-12-24T06:56:35.914660+00:00`  
**Dataset:** `echoes_wildlife_triage` (`ab46f759-1d77-42d5-823f-f85b0f97f1cb`)  
**Adaption AI Inference Model Connected:** `False`  
**Fine-Tuning Status:** Stopped after dataset preparation (`fine_tuning_started=False`)

---

## 1. Platform-Reported vs Locally Measured Quality Metrics

> **Important Distinction:** Platform-reported quality scores (`9.0 -> 9.8`, `+8.9%`) reflect rubric/checklist scoring on Adaption AI (`checklist_total_score`), whereas ECHOES local validation enforces strict investigation-engine JSON schemas, enum invariants, provenance equality, and ecological consistency.

| Metric | Platform-Reported | Locally Verified |
|---|---|---|
| Total Adapted Records | 2409 | 2409 |
| Original Transformed Rows | 1709 | 1709 |
| Similar-Task Synthetic Rows | 500 | 500 |
| Science-Domain Synthetic Rows | 200 | 200 |
| Quality Score / Acceptance Rate | 9.0 -> 9.8 (+8.9%) | **207 / 2409 (8.59%)** |

---

## 2. Export Inspection & Provenance Findings

- **Actual Export Location:** `datasets/output/echoes_adapted.json` (JSON array of 2,409 records; 12 columns including `prompt`, `completion`, `enhanced_prompt`, `enhanced_completion`, `context`, `original_context`, `expand_row_source`, `persona_injection`, `checklist_total_score`, `checklist_max_score`).
- **Original Training Match:** `1709 / 1709` matched 1-to-1 by exact `original_context` (`0` context mutations).
- **Holdout Isolation Verified:** `0` overlapping records across all `342` isolated records in `datasets/adaption/input/echoes_instructions_dev_holdout.jsonl`.
- **Duplicate Records Detected:** `0`
- **Schema Failures (Invalid JSON / Missing Keys / Invalid Enum):** `1523`
- **Unsupported Scientific Claims:** `0`
- **Synthetic Acceptance Rate:** `0.00%` (`0` of `700` synthetic rows accepted; `200` off-task science MCQs and `500` ungrounded/schema-drifted synthetic rows quarantined).

---

## 3. Original vs Adapted Label & Format Drift

- **Assessment Label Changes:** `213` records altered original ECHOES triage labels:
- `KNOWN->AMBIGUOUS`: 154
- `AMBIGUOUS->KNOWN`: 28
- `AMBIGUOUS->POTENTIALLY_UNFAMILIAR`: 9
- `KNOWN->POTENTIALLY_UNFAMILIAR`: 22
- **Candidate Species Schema Drift (Original 1,709):** `{'name_with_code': 622, 'list_len_1': 343, 'list_len_3': 666, 'list_len_2': 69, 'exact_code': 8, 'list_len_0': 1}` (most altered from canonical 7-char species codes to multi-species `list` objects or `"Common Name (code)"` strings).
- **Strict Zero-Canonicalization Pass Count:** `3` (before normalizing `"Common Name (code)" -> "code"`, priority case, and markdown JSON fences).
- **Validated & Canonicalized Enhanced Records Accepted:** `207` (strictly retaining original `assessment`, canonical top-1 `candidate_species` code, verified numeric bounds, and zero label/modality/ecological contradictions).

---

## 4. Rejection & Quarantine Breakdown

| Rejection Reason | Count |
|---|---|
| `invalid_assessment_enum_drift` | 1322 |
| `candidate_species_non_scalar_schema:list_len_3` | 666 |
| `synthetic_ungrounded_observation_quarantined` | 500 |
| `candidate_species_non_scalar_schema:list_len_1` | 343 |
| `non_target_or_invalid_synthetic_species:list_len_2` | 263 |
| `unrelated_science_domain_synthetic` | 200 |
| `assessment_label_changed:KNOWN_to_AMBIGUOUS` | 154 |
| `empty_or_non_string_evidence_summary` | 133 |
| `missing_required_completion_fields` | 92 |
| `non_target_or_invalid_synthetic_species:non_string_NoneType` | 91 |
| `candidate_species_non_scalar_schema:list_len_2` | 69 |
| `non_target_or_invalid_synthetic_species:list_len_1` | 59 |
| `non_target_or_invalid_synthetic_species:list_len_3` | 53 |
| `non_target_or_invalid_synthetic_species:unrecognized_string` | 29 |
| `assessment_label_changed:AMBIGUOUS_to_KNOWN` | 28 |
| `assessment_label_changed:KNOWN_to_POTENTIALLY_UNFAMILIAR` | 22 |
| `invalid_priority_schema` | 17 |
| `empty_or_non_string_uncertainty_reason` | 10 |
| `assessment_label_changed:AMBIGUOUS_to_POTENTIALLY_UNFAMILIAR` | 9 |
| `non_target_or_invalid_synthetic_species:list_len_0` | 5 |
| `invented_or_mismatched_confidence_in_text` | 1 |
| `candidate_species_non_scalar_schema:list_len_0` | 1 |

---

## 5. Fine-Tuning Readiness & Exports

Created inside `datasets/adaption/validated/`:
1. `echoes_validated.jsonl` — `207` strict schema-compliant `{"prompt", "context", "completion"}` records.
2. `echoes_rejected.jsonl` — `2202` quarantined/rejected records with structured diagnostics.
3. `validation_summary.json` — Machine-readable summary matching `reports/adaption_validation_summary.json`.
4. `training_provenance.csv` — Complete 2,409-row audit trail.

**Recommended Strategy:** Proceed to offline LLM fine-tuning evaluation combining verified echoes_validated.jsonl (207 enhanced rows) with clean echoes_training.jsonl (1709 original baseline rows), using isolated 342-row echoes_instructions_dev_holdout.jsonl strictly for evaluation.
