# ECHOES Phase 3C — Adaption AI Ecological Evidence & Instruction Data Plan

**Document Status:** Phase 3C Preparation Only (No data uploaded, no synthetic records generated, no credits consumed)  
**Target Platform Capabilities:** Adaption AI Data Curation / Expansion / AutoScientist Workflows  

---

## 1. Purpose and Scientific Guardrails

In ECHOES, Adaption AI will NOT replace raw acoustic or visual classifiers on untouched media, nor will it fabricate field observations. Instead, after multimodal classifiers and the preliminary ecological lookup produce **grounded, structured evidence**, Adaption AI instruction workflows (`prompt`, `context`, `completion`) will train and evaluate a structured **scientific evidence-reasoning and investigation prioritization module** that assigns observations into one of four outcomes:

- `KNOWN`
- `POTENTIALLY_UNFAMILIAR`
- `NOISE`
- `AMBIGUOUS`

### Mandatory Safety & Leakage Guardrails
1. **Zero Held-Out Species Exposure:** The four held-out unfamiliar species (`ashpri1`, `grejun2`, `mawthr1`, `whcbar1`) and their GBIF ecological profiles (`datasets/metadata/unfamiliar_ecological_profiles.json`) **must never appear** in any Adaption training or expansion prompt, context, or label.
2. **Untouched Test Set Isolation:** No untouched evaluation media, soundscapes, or held-out iNaturalist observations overlapping cleaned GBIF records (`inaturalist_image_overlap`) may enter Adaption training pipelines.
3. **No Fabricated Model Predictions or Synthetic GPS:** Instruction completions are strictly constructed from real model outputs (post-Phase 4/5) paired with actual cleaned GBIF profile summaries and explicit missing-field indicators.
4. **Scientific Caution:** Outputs never claim discovery of a "new species"; unfamiliar signals are routed to `POTENTIALLY_UNFAMILIAR` or `AMBIGUOUS` for human verification.

---

## 2. Proposed Text-Based Instruction Schema

Each Adaption AI record uses a reproducible three-field JSONL structure derived strictly from verified pipeline outputs:

```json
{
  "observation_id": "string (split-verified training/validation ID)",
  "scenario_type": "string (one of the 7 grounded scenarios)",
  "prompt": "string (standardized investigation triage question and decision rules)",
  "context": "string (structured JSON/YAML block of acoustic predictions, visual predictions, quality flags, and GBIF ecological plausibility lookup results)",
  "completion": "string (structured JSON containing final_category, investigation_priority, evidence_conflicts, limitations, and grounded_explanation)"
}
```

### Context Fields Grounded in Phase 3C Outputs
From `src/echoes/ecology/plausibility.py` (`EcologicalAssessment`) and upstream classifiers:
- `audio_evidence`: top predicted `KNOWN` species, calibrated/raw score, open-set novelty distance, signal quality / SNR / overlap flag.
- `visual_evidence`: top predicted `KNOWN` species, detector status (animal present / empty / occluded), quality score.
- `ecological_context`:
  - `interpretation`: `SUPPORTED` | `UNUSUAL` | `INSUFFICIENT_EVIDENCE`
  - `geographic_support`, `seasonal_support`, `elevation_compatibility`, `habitat_support`
  - `reference_sample_size` and `data_completeness` (e.g., `elevation_pct`, `habitat_pct`)
  - `limitations` (including GBIF sampling-bias and missing-value caveats)

---

## 3. Seven Grounded Instruction-Data Scenarios

### Scenario 1: Ecologically Supported Bird Observation
- **Condition:** High-confidence `KNOWN` acoustic/visual match (`blhori1` in Tamil Nadu, February) + GBIF `geographic_support=SUPPORTED` and `seasonal_support=SUPPORTED`.
- **Prompt:** Assess combined multimodal and ecological evidence and assign final category and priority.
- **Context:** Audio predicts `blhori1` (high confidence, low novelty score); visual confirms `blhori1`; GBIF lookup shows strong regional & monthly support in Western Ghats/Tamil Nadu.
- **Completion:** `final_category: KNOWN`, `investigation_priority: LOW`, explanation citing convergent audio/visual evidence and verified regional/seasonal GBIF presence.

### Scenario 2: Unusual Geographical Observation
- **Condition:** Clear biological signal matching a `KNOWN` species acoustically/visually, but recorded outside its primary GBIF reference grid radius (`geographic_support=UNUSUAL`).
- **Prompt:** Resolve multimodal observation where spatial context deviates from GBIF reference density without discarding valid signal evidence.
- **Context:** High-clarity call matching `putbab1` outside dense Western Ghats GBIF cells (`nearby_count < threshold`), noting sampling bias caveat.
- **Completion:** `final_category: AMBIGUOUS` (or `KNOWN` with `vagrancy/range-extension` audit flag if both modalities strongly agree), `investigation_priority: HIGH`, explicitly citing that GBIF sparsity outside sampled clusters does not prove biological absence and recommending expert review.

### Scenario 3: Missing Ecological Metadata
- **Condition:** Observation lacks GPS, date, elevation, or habitat (`elevation_compatibility=NOT_PROVIDED`, `habitat_support=INSUFFICIENT_EVIDENCE`), while acoustic or visual media are clear.
- **Prompt:** Classify wildlife observation when elevation and habitat metadata are absent from both the observation and sparse GBIF reference fields.
- **Context:** Valid `ruftre2` call in Karnataka with missing elevation/habitat (`completeness < 5%` in GBIF); `geographic_support=SUPPORTED`, `seasonal_support=SUPPORTED`.
- **Completion:** `final_category: KNOWN`, explanation explicitly refusing to reject the detection due to missing elevation/habitat and documenting metadata gaps accurately.

### Scenario 4: Conflicting Species Evidence
- **Condition:** Acoustic model predicts species A (`asikoe2`), visual model detects species B (`whtkin2`) or overlapping calls detected (`Zenodo`-like multi-species scenario), while ecological context supports one or both.
- **Prompt:** Reconcile modality conflict and determine whether overlapping biological signals or misidentification occurred.
- **Context:** `audio_top1=asikoe2`, `visual_top1=whtkin2`, `overlap_probability=HIGH`, both `SUPPORTED` ecologically in Kerala in March.
- **Completion:** `final_category: AMBIGUOUS`, `evidence_conflicts: ["acoustic_visual_species_mismatch", "possible_multi_species_scene"]`, `investigation_priority: MEDIUM`, recommending separated time-window/bounding-box inspection.

### Scenario 5: Insufficient Reference Coverage
- **Condition:** Reference sample size below minimum threshold (`reference_sample_size < 30`) or missing coordinates and month (`interpretation=INSUFFICIENT_EVIDENCE`), paired with borderline acoustic novelty.
- **Prompt:** Assign conservative outcome when ecological reference evidence cannot confirm or refute the biological observation.
- **Context:** Moderate acoustic similarity to a `KNOWN` species with elevated open-set distance; `ecological_context.interpretation = INSUFFICIENT_EVIDENCE`.
- **Completion:** `final_category: POTENTIALLY_UNFAMILIAR` (if high novelty) or `AMBIGUOUS`, explicitly stating that missing GBIF reference coverage prevents ecological confirmation and must not trigger new-species claims.

### Scenario 6: Unexpected Seasonal Observation
- **Condition:** Coordinates fall within Western Ghats range (`geographic_support=SUPPORTED`), but observation month has near-zero GBIF seasonal share (`seasonal_support=UNUSUAL`).
- **Prompt:** Evaluate possible phenological anomaly, migrant timing shift, or classifier confusion when seasonal GBIF share is rare.
- **Context:** Moderate acoustic prediction for `tibfly3` in a month representing `<1.5%` of GBIF records; visual evidence degraded or absent.
- **Completion:** `final_category: AMBIGUOUS`, `investigation_priority: MEDIUM_HIGH`, flagging seasonal mismatch alongside citizen-science seasonal observation bias.

### Scenario 7: Low-Quality Wildlife Evidence
- **Condition:** Heavy ESC-50-type rain/anthropogenic noise, low-light/infrared/occluded camera-trap frame, or low SNR audio paired with weak model confidence.
- **Prompt:** Distinguish environmental/sensor degradation from genuine biological novelty.
- **Context:** Degraded infrared camera frame (`visibility_flag=LOW_LIGHT_OCCLUDED`) or high noise energy (`NOISE` vs weak biological peak), `interpretation=INSUFFICIENT_EVIDENCE`.
- **Completion:** `final_category: NOISE` (if non-biological energy dominates) or `AMBIGUOUS` (if faint biological structure remains), `investigation_priority: LOW_OR_QUALITY_REVIEW`, avoiding false `POTENTIALLY_UNFAMILIAR` escalation on sensor noise.

---

## 4. Planned Post-Split Workflow (Phase 4+ Execution Gate)

1. **Finalize Media Splits First:** Partition `KNOWN` species media cleanly by recording source, site, and contributor (`docs/DATA_LEAKAGE_PREVENTION.md`) before generating any Adaption JSONL records.
2. **Collect Real Classifier Outputs on Validation/Train Folds:** Obtain genuine audio, vision, and ecological lookup tuples (zero synthetic model scores).
3. **Evaluate Baseline vs. Adaption-Enhanced Pipeline:** Compare identical untouched test observations (`KNOWN`, held-out `UNFAMILIAR`, `NOISE`, `SOUNDSCAPE`, and `CAMERA_TRAP` test sets) to measure hallucination suppression, conflict resolution accuracy, and priority ranking uplift.
