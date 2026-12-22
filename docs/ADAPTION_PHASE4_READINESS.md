# ECHOES — Adaption AI Phase 4 Readiness Report

**Status:** Phase 3D Preparation Complete (Zero Adaption API calls or credits consumed; zero held-out/test exposure)  
**Input Foundation:** `datasets/adaption/input/training_metadata.csv` (strictly `TRAIN`-split known-species records only)

---

## 1. Available Eligible Training Observations
Only verified, non-conflicted `KNOWN` species observations assigned to the `TRAIN` split are included in `training_metadata.csv` (see `datasets/splits/split_summary.json` for exact audio/image training counts after grouped contributor splitting). Held-out `VALIDATION`, `TEST`, `UNFAMILIAR_TEST`, `SOUNDSCAPE_EVALUATION`, `CAMERA_TRAP_EVALUATION`, `NOISE_VALIDATION`, `NOISE_TEST`, and `QUARANTINE` rows are strictly excluded.

## 2. Real Data Quality Issues Suitable for Improvement
Phase 3D measured real-world degradations across the corpus (preserved rather than silently deleted):
- **Acoustic silence & weak labels:** Many Xeno-canto/BirdCLEF field recordings exhibit high silence percentages (`HIGH_SILENCE_GT_50PCT`) across 5-second segments, meaning recording-level labels do not imply focal vocalisation in every segment.
- **Short clips & clipping:** Clips under `5.0s` (`SHORT_DURATION_LT_5S`) require zero-padding and amplitude clipping (`CLIPPING_DETECTED`) occurs in field uploads.
- **Visual blur, exposure & aspect variance:** Wildlife photographs exhibit natural motion blur (`BLURRY_LAPLACIAN_LT_100` / `EXTREME_BLUR_LT_30`), low-light backlighting, and obscured/missing GPS coordinates (`MISSING_COORDINATES`, `COORDINATES_OBSCURED`).
- **Ecological metadata sparsity:** GBIF reference data lacks elevation (`100%` missing) and habitat (`~99.56%` missing), requiring reasoning prompts that explicitly handle `INSUFFICIENT_EVIDENCE` rather than hallucinating habitat constraints.

## 3. Underrepresented Species & Difficult Observation Scenarios
- Among the 10 known species, audio counts span roughly `~104` (`tibfly3`) to `~275` (`asikoe2`), while images are balanced at `150` per known species.
- Acoustic-visual difficult scenarios from Phase 3B/3D manifests include:
  1. `UNKNOWN_CONFLICT`: Audio and vision classifiers disagree (or concurrent vocalisations overlap).
  2. `HIGH_SILENCE_OR_NOISE`: Weak focal SNR mixed with `NOISE_TRAIN` environmental rain/wind/insect/anthropogenic interference.
  3. `LOW_QUALITY_VISION`: Motion-blurred or low-light observations where visual confidence should be dampened.
  4. `ECOLOGICAL_UNUSUAL_OR_SPARSE`: Valid acoustic/visual detection paired with rare seasonal/spatial GBIF support or missing GPS/elevation/habitat.
  5. `OPEN_SET_NOVELTY_CALIBRATED_ON_LOKSO`: Using leave-one-known-species-out (LOKSO) folds built strictly from `audio_train` / `image_train` to calibrate `POTENTIALLY_UNFAMILIAR` vs. `AMBIGUOUS` thresholds without touching the 4 held-out unfamiliar species.

## 4. Proposed Synthetic & Expansion Strategy (Post-Phase 4 Baseline Predictions)
1. **Do NOT convert raw waveforms or raw numeric matrices into unsupported Adaptive Data text formats.** First train/run ECHOES local audio (`log_mel_spectrogram` + CNN/AST backbone) and vision (`224x224` ConvNeXt/EfficientNet backbone) baselines on `audio_train`/`image_train` and extract genuine validation/OOF predictions, novelty distances, and signal quality indicators.
2. **Instruction Record Construction:** Pair real OOF/train prediction traces + quality flags + `EcologicalPlausibilityLookup` outputs into `(prompt, context, completion)` JSONL records targeting `KNOWN`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, and `AMBIGUOUS`.
3. **Adaptive Data (`datasets.adapt`, `datasets.augment`, `datasets.invent`):**
   - Use `datasets.adapt` to refine reasoning consistency and remove contradiction in structured ecological explanations.
   - Use `datasets.augment` / `datasets.invent` (budget-checked via `estimate=True` first) exclusively to expand rare conflict, degraded-quality, and `tibfly3`/`gybpri1` underrepresented `TRAIN` scenarios up to `>= 1,000` high-quality SFT rows.

## 5. Proposed AutoScientist Workflow & Fair Evaluation
- **Model Family:** AutoScientist SFT/DPO fine-tuning on an open-weight reasoning/VLM backbone (`Gemma 3 4B` or comparable candidate supported by AutoScientist) trained on curated Phase 4+ `(prompt, context, completion)` traces.
- **Comparison Protocol:** Evaluate **Baseline Local Multimodal + Rule-Based Plausibility** vs. **Adaption-Enhanced Reasoning & Curated Pipeline** on the exact same frozen `audio_test`, `image_test`, `unfamiliar_audio_test`, `unfamiliar_image_test`, `soundscape_evaluation`, `camera_trap_evaluation`, and `noise_test` datasets.

## 6. Realistic Limitations
- Adaption AI operates over text/multimodal reasoning records (`>= 1,000` rows for AutoScientist); it complements, rather than replaces, raw DSP acoustic CNNs and visual detectors.
- Weak BirdCLEF segment labels and absent GBIF elevation/habitat fields must remain explicitly documented in model explanations so AutoScientist checkpoints never fabricate ecological certainty.
