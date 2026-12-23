# ECHOES Phase 4D — OOF Evidence & Adaption Instruction Dataset Report

## 1. Leakage Audit Summary
- Audit Status: **PASS** (`reports/phase4d_leakage_audit.json`)
- Total Eligible Observations: **2051** (`1042` images + `1009` audio recordings)
- Split/Duplicate/Contributor Crossings Across OOF Boundaries: **0**
- Validation / Test / Unfamiliar / Quarantine Contamination: **0**
- Excluded GBIF-iNaturalist Circular Overlaps: **325**

## 2. Out-of-Fold Closed-Set Baseline Results (TRAIN-Only)
| Modality | Total OOF | OOF Accuracy | OOF Macro F1 | Raw ECE | Inner-Calibrated ECE | Mean Fold Temp |
|---|---:|---:|---:|---:|---:|---:|
| Image (EfficientNet-B0) | 1042 | 75.43% | 75.49% | 0.02236 | 0.02299 | 1.0474 |
| Audio MIL (EfficientNet-B0) | 1009 | 70.47% | 69.90% | 0.14682 | 0.02605 | 2.0985 |

> **Methodological Note:** OOF predictions come from 5 fold-specific models whose 3-fold inner training sets overlap. Thus OOF metrics reflect development estimates, whereas Phase 4A/4B validation sets remain untouched and Phase 6 test sets remain completely frozen.

## 3. Per-Species OOF F1 Breakdown
| Species | Image n | Image OOF F1 | Audio n | Audio OOF F1 |
|---|---:|---:|---:|---:|
| `asikoe2` | 105 | 66.02% | 192 | 78.68% |
| `bladro1` | 103 | 66.03% | 84 | 62.96% |
| `blhori1` | 105 | 78.82% | 97 | 68.29% |
| `comior1` | 105 | 75.47% | 106 | 54.11% |
| `gybpri1` | 101 | 77.67% | 72 | 78.38% |
| `houcro1` | 103 | 71.96% | 96 | 84.49% |
| `putbab1` | 105 | 84.21% | 110 | 80.00% |
| `ruftre2` | 105 | 72.48% | 89 | 47.73% |
| `tibfly3` | 105 | 84.00% | 59 | 78.63% |
| `whtkin2` | 105 | 78.26% | 104 | 65.70% |

## 4. Adaption Instruction Dataset Summary
- Output Files: `datasets/adaption/input/echoes_real_instructions.jsonl` (`.csv`)
- Total Clean Instruction Rows: **2051** (0 duplicates, rule-generated supervision strictly separated in `datasets/adaption/audit/instruction_provenance.csv`)
- Group-Aware Dev Split: **1709** `adaption_train` / **342** `adaption_eval_holdout`
- Assessments: `{'AMBIGUOUS': 1475, 'KNOWN': 576}`
- Scenarios: `{'ecologically_unusual_observation': 973, 'supported_known_species': 576, 'ambiguous_low_confidence': 235, 'ambiguous_conflicting_evidence': 126, 'additional_verification_required': 118, 'insufficient_observation_quality': 23}`
- Investigation Priorities: `{'HIGH': 973, 'LOW': 576, 'MEDIUM_HIGH': 324, 'MEDIUM': 178}`

## 5. Visualizations Generated (`reports/figures/phase4d/`)
- `adaption_dataset_modality_balance.png`
- `audio_oof_fold_performance.png`
- `audio_segment_disagreement_distribution.png`
- `ecological_plausibility_outcomes.png`
- `image_oof_fold_performance.png`
- `instruction_assessment_distribution.png`
- `instruction_priority_distribution.png`
- `oof_confidence_distributions.png`
- `species_oof_f1_comparison.png`
