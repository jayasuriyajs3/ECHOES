# ECHOES Phase 4C — Adaption AI Training-Only Out-of-Fold Readiness Report

**Status:** Ready for Phase 5 Execution (Zero OOF retraining executed; zero Adaption AI credits consumed)

## 1. Out-of-Fold (OOF) Training Plan Audit
- **Image OOF Plan (`datasets/splits/image_train_oof_plan.csv`):** `1042` `TRAIN` images across `5` grouped folds (`550` unique contributor/duplicate groups; `0` group overlap across folds).
- **Audio OOF Plan (`datasets/splits/audio_train_oof_plan.csv`):** `1009` `TRAIN` recordings across `5` grouped folds (`302` unique contributor/duplicate groups; `0` group overlap across folds).
- **Leakage Guarantee:** Each training record receives calibrated logits, probabilities, entropy, margin, and embeddings from the fold model that did **not** train on that observation or any observation sharing its `split_group_id`.

## 2. Empirical 5-Fold OOF Runtime Estimate (RTX 4050 6GB GPU)
- **Measured 1-run Image training duration (`17` epochs, `n=1,042`):** `526.6s` (`~8.78 min`).
  - **Estimated 5-fold Image OOF runtime (80% fold size, ~17 epochs/fold):** **~35.1 minutes** total.
- **Measured 1-run Audio training duration (`26` epochs):** `897.3s` total (`~549.2s` / `~9.15 min` when reusing existing `1.296 GB` float16 spectrogram cache).
  - **Estimated 5-fold Audio OOF runtime (cached spectrograms, 80% fold size):** **~36.6 minutes** total.
- **Combined 5-Fold Dual-Modality OOF Generation Estimate:** **~71.7 minutes**.

## 3. Target Instruction Dataset Schema (`prompt` / `context` / `completion`)
- **`prompt`:** Investigation triage prompt requesting 4-way classification (`KNOWN`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, `AMBIGUOUS`), plausibility assessment, and priority without ever claiming a new-species discovery.
- **`context`:**
  - Calibrated top-k species predictions & scalar temperature-scaled confidences (OOF only; never raw validation/test/unfamiliar records)
  - Prediction entropy & top-1 vs top-2 confidence margin
  - Signal/visual quality indicators (`blur_laplacian_var`, `brightness_mean`, `silence_pct`, `clipping_pct`, `duration_sec`, `segment_disagreement_score`)
  - Available GBIF ecological lookup support (`SUPPORTED`, `UNUSUAL`, `INSUFFICIENT_EVIDENCE`)
  - Missing-modality indicators & cross-evidence disagreement flags
  - **Strict Non-Leakage Constraint:** Ground-truth species labels NEVER appear inside `prompt` or `context`.
- **`completion`:** Structured JSON assigning grounded investigation category, species hypothesis (or null), calibrated uncertainty note, ecological reasoning, and field priority.