# Phase 13F — Adaption AI Model Evaluation Report

**Generated:** `2026-12-24T16:41:30.322072+00:00`  
**Evaluation Coverage:** Pilot Evaluated (`10 / 342` records; `332` remaining marked PENDING — GPU evaluation halted cleanly per directive)  
**Run ID:** `fcd9a25e-8d04-4d6e-aa16-79d85514d509` (`b8e77853-e39d-4f4f-8c38-4056b9a72620`)  
**Compatible HF Base Model:** `google/gemma-3-4b-pt` (`Gemma3ForCausalLM`)  
**Quantization & Hardware:** `bitsandbytes_nf4_4bit_fp16` on RTX 4050 (6 GB VRAM), Peak VRAM `3316.28 MB`, LoRA Verified=`True`

---

## 1. Platform Metrics vs. Offline Evaluation Honesty

- **Platform-Reported Best Win Rate:** `95.35%` (Adaption AI AutoScientist internal rubric, NOT species classification accuracy).
- **Offline Evaluation Status:** `10 / 342` holdout observations evaluated locally across all 3 approaches (deterministic baseline, base `google/gemma-3-4b-pt`, and Adaption LoRA); the remaining `332` holdout records are explicitly marked **PENDING** after halting full GPU evaluation cleanly to preserve pilot artifacts without further GPU runs.
- **Holdout Isolation Audit:** `342` isolated holdout records; overlap with fine-tuning corpora = `{'echoes_finetune.jsonl': 0, 'echoes_instructions_dev_train.jsonl': 0, 'echoes_training.jsonl': 0}` (0 leakage).
- **Reference Label Caveat:** Reference triage labels in `echoes_instructions_dev_holdout.jsonl` represent ECHOES deterministic Phase 4D OOF reference labels rather than independent expert-verified biological ground truth.

---

## 2. Pilot Holdout Comparison (10 / 342 Evaluated · 332 Pending)

| Metric | Approach A: Deterministic Engine | Approach B: Base Gemma 3 4B | Approach C: Adaption LoRA |
|---|---:|---:|---:|
| Evaluated Records | 10 | 10 | 10 |
| Valid JSON (Raw) | 100.00% | 0.00% | 20.00% |
| Valid JSON (Cleaned) | 100.00% | 0.00% | 40.00% |
| Required Schema Compliance | 100.00% | 0.00% | 10.00% |
| Guardrail Pass Rate | 100.00% | 0.00% | 10.00% |
| Assessment Agreement | 100.00% | 0.00% | 20.00% |
| Candidate Species Agreement | 100.00% | 0.00% | 30.00% |
| Priority Agreement (Canonical) | 70.00% | 0.00% | 0.00% |
| Action Agreement (Family) | 70.00% | 0.00% | 10.00% |
| Macro Precision / Recall / F1 | 100.00% / 100.00% / 100.00% | 0.00% / 0.00% / 0.00% | 50.00% / 16.66% / 25.00% |
| Unsupported Species Claim Rate | 0.00% | 0.00% | 0.00% |
| Confidence Mismatch Rate | 0.00% | 0.00% | 0.00% |
| Unsupported Ecological Claim Rate | 0.00% | 0.00% | 0.00% |
| Missing Evidence Handling Rate | 100.00% | 0.00% | 40.00% |
| Unsupported Discovery Claim Rate | 0.00% | 0.00% | 0.00% |
| Avg / P50 / P95 Latency (ms) | 0.03 / 0.03 / 0.04 | 540.13 / 543.05 / 577.61 | 52104.06 / 57624.97 / 77237.31 |
| Peak GPU VRAM (MB) | 0.0 | 3295.03 | 3300.26 |

---

## 3. Limitations of Automated Scientific Claim Checking
- Deterministic regex and numeric tolerance checks catch explicit species fabrication, held-out species leaks, ecological polarity contradictions, new-species discovery claims, missing-modality hallucinations, and confidence drift (`> 0.05`).
- Paraphrased subtle ecological nuances that do not contradict structured enum fields still require periodic human expert spot review.

## 4. Generated Charts (`reports/figures/phase13f/`)
- `training_loss_curve.png`
- `dataset_curation_pipeline.png`
- `model_comparison.png`
- `schema_compliance.png`
- `assessment_confusion_matrices.png`
- `unsupported_claim_analysis.png`
- `scientific_consistency.png`
- `inference_latency.png`
- `gpu_memory_usage.png`
- `provider_architecture.png`