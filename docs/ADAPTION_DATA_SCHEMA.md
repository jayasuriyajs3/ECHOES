# ECHOES — Adaption AI Structured Data Schema (Phase 3A Prep)

> **Phase 3A Guardrail:** This document defines the local metadata/instruction schema only. No model predictions have been fabricated, no synthetic records have been generated, no held-out unfamiliar species are included in training prep, and no data has been uploaded to Adaption AI or consumed credits.

## 1. Purpose & Alignment with Verified Adaption AI Capabilities

As verified in [ADAPTION_AI_PLAN.md](file:///d:/ooty%20hacks/docs/ADAPTION_AI_PLAN.md) (`https://docs.adaptionlabs.ai/`), Adaption AI's `Adaptive Data` (`datasets.adapt`, `datasets.augment`, `datasets.invent`, `datasets.get_evaluation`) and `AutoScientist` (`autoscientist.create`) consume structured `.jsonl` / `.csv` / `.parquet` records mapped to column roles:
- `prompt`
- `context` (supports multiple context columns, including optional `image` references)
- `completion`
- `chat` (optional multi-turn follow-up)

In ECHOES, Adaption AI will operate on **clean `train`-split multimodal evidence summaries** (never `val`, never `test`, and never `holdout_unfamiliar_species_ids` in supervised training) to improve data quality, expand rare/conflict training scenarios, and train an evidence-reasoning and scientific investigation explanation model.

## 2. Proposed JSONL Record Schema (`datasets/adaption/input/`)

| Field | Adaption Role | Type | Description |
|---|---|---|---|
| `observation_id` | Metadata / ID | `string` | Unique ECHOES registry ID from `datasets/metadata/dataset_registry.csv` |
| `split` | Metadata | `string` | Must equal `"train"` for Adaption training ingestion (`"val"`/`"test"` excluded) |
| `prompt` | `prompt` | `string` | Structured instruction requesting 4-way classification (`KNOWN`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, `AMBIGUOUS`), ecological plausibility assessment, and investigation priority |
| `observation_evidence` | `context` | `string` | Real modality presence, duration/resolution, coordinates, date, and contributor metadata |
| `audio_prediction_evidence` | `context` | `string` | Top-k acoustic classifier logits/calibrated probabilities, SNR, noise probability, overlap score (populated only in Phase 4+ from actual trained model outputs) |
| `visual_prediction_evidence` | `context` | `string` | Top-k vision classifier probabilities, animal detector count/boxes, blur/occlusion quality flags (populated only in Phase 4+ from actual trained model outputs) |
| `ecological_context` | `context` | `string` | Western Ghats / Nilgiris elevation band, GBIF seasonal/spatial plausibility score, and habitat consistency |
| `evidence_conflicts` | `context` | `string` | Explicit flags when audio vs. vision disagree, ecological plausibility is low, or acoustic overlap / multi-animal frames occur |
| `observation_quality` | `context` | `string` | Signal quality summary (audio rating/SNR, image resolution/blur/occlusion notes, missing-modality flags) |
| `image_path` | `context` (optional `image`) | `string \| null` | Project-relative path to verified image when VLM context is used |
| `completion` | `completion` | `string` (JSON) | Expected grounded decision (`decision_category`, `species_code`, `calibrated_confidence`, `ecological_plausibility`, `investigation_priority`, `grounded_explanation`) |
| `provenance` | Metadata | `string` | `"real_train_single_or_paired"` vs. `"adaption_augmented"` vs. `"adaption_invented"` |

## 3. Canonical Example Structure (Illustrative Placeholder Schema Only)

```json
{
  "observation_id": "<registry_observation_id>",
  "split": "train",
  "prompt": "Assess this Western Ghats wildlife observation. Classify into exactly one of KNOWN, POTENTIALLY_UNFAMILIAR, NOISE, or AMBIGUOUS; never claim a new species discovery; evaluate ecological plausibility; and assign investigation priority with grounded evidence.",
  "observation_evidence": "Modality: <audio|image|multimodal>; Region: <lat, lon or unknown>; Date: <YYYY-MM-DD or unknown>",
  "audio_prediction_evidence": "<populated from trained Phase 4 audio model outputs; none in Phase 3A>",
  "visual_prediction_evidence": "<populated from trained Phase 4 vision model outputs; none in Phase 3A>",
  "ecological_context": "<GBIF elevation/range prior for Western Ghats & Nilgiris>",
  "evidence_conflicts": "<none | cross_modal_disagreement | out_of_range_elevation | overlapping_signals>",
  "observation_quality": "<audio_snr_or_rating; image_resolution_and_occlusion_flags>",
  "image_path": null,
  "completion": "{\"decision_category\": \"KNOWN|POTENTIALLY_UNFAMILIAR|NOISE|AMBIGUOUS\", \"species_code\": \"<code_or_null>\", \"calibrated_confidence\": 0.0, \"ecological_plausibility\": \"HIGH|MEDIUM|LOW|UNKNOWN\", \"investigation_priority\": \"LOW|MEDIUM|HIGH\", \"grounded_explanation\": \"<concise evidence-linked rationale>\"}",
  "provenance": "schema_placeholder_only"
}
```

## 4. Strict Data Hygiene Rules for Phase 5 Execution
1. **Zero Unfamiliar Leakage:** Species in `holdout_unfamiliar_species_ids` (`ashpri1`, `mawthr1`, `whcbar1`, `grejun2`) and `QUARANTINED` audio recordings (`secondary_label_unfamiliar_overlap`) are strictly excluded from all Adaption training inputs.
2. **Untouched Test Split:** Real `test` observations never enter `datasets.adapt`, `datasets.augment`, or `datasets.invent`.
3. **No Empty-Field Fabrication:** Missing GPS coordinates, dates, or absent modalities are represented explicitly as `"unknown"` / `null`, never guessed.
