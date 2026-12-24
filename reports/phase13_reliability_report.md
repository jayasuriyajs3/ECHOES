# ECHOES Phase 13 — Prediction Reliability Audit & Multimodal Fusion Report

**Scope & Scientific Guardrails:** All diagnostic threshold updates (`configs/open_set_thresholds_v2.json`) were derived strictly from known training/validation data (`audio_validation.csv` n=239, `image_validation.csv` n=231, ESC-50 Fold-4 `noise_validation.csv` n=368 non-bird recordings). Zero held-out unfamiliar species (`ashpri1`, `grejun2`, `mawthr1`, `whcbar1`), test splits, or species-specific rules were used during rule design. Frozen `configs/open_set_thresholds.json` (v1) remains untouched on disk to preserve the 15-artifact Hugging Face Hub SHA-256 verification manifest (`models/artifact_manifest_onnx.json`).

---

## 1. Root Cause Analysis (`inat_157429304_272201776.jpeg` + `XC163887.ogg`)

1. **Ground Truth & Runtime Parity:** Both `inat_157429304_272201776.jpeg` (`image_test.csv`) and `XC163887.ogg` (`audio_test.csv`) carry verified ground-truth label `asikoe2` (Asian Koel). PyTorch CPU and ONNX Runtime CPU produced virtually identical calibrated probabilities (`max |Δp| = 0.001344`), confirming zero ONNX export or preprocessing parity defects.
2. **Visual Confusion (Expected Backlit Silhouette):** `inat_157429304_272201776.jpeg` depicts a dark, backlit silhouette bird against bright background; the image EfficientNet-B0 predicted Black Drongo (`bladro1`, 69.9%, margin 0.50, prototype cosine distance 0.2828 -> `KNOWN`, novelty 0.461).
3. **Audio Noise Misclassification Bug (Primary Cause):** On `XC163887.ogg`, the audio MIL classifier correctly predicted Asian Koel (`asikoe2`) at `78.8%` calibrated confidence (`99.5%` raw softmax, margin `0.734`, `3/3` unanimous usable segments, `segment_disagreement = 0.0`, `silence = 0.0%`, `spectral_flatness = 0.0085`). However, `src/echoes/open_set/detector.py` (v1) fired `NOISE` because:
   ```text
   (centroid <= 1347.97 Hz OR flatness >= 0.0642) AND (cos_dist >= 0.1616 OR conf < 0.72)
   ```
   Since Asian Koel calls are low-frequency tonal vocalizations (`centroid = 604.8 Hz`) and `cos_dist = 0.1874` marginally exceeded `0.1616` (the validation 85th percentile), v1 triggered `NOISE` despite `flatness = 0.0085`, `3/3` consistent segments, and `78.8%` calibrated confidence.
4. **Multimodal Fusion Amplification Bug:** Because audio was labeled `NOISE`, `src/echoes/fusion/multimodal.py` Case `2b` (`IMAGE_VALID_AUDIO_NON_BIOLOGICAL`) discarded the audio evidence entirely and elevated the image prediction (`Black Drongo`) directly to `KNOWN`.

---

## 2. Audio Noise Rejection Audit (Validation Data Only)

### Observed Distributions (Validation)
- **`audio_validation.csv` (`n=239`):** Baseline v1 rejected **31/239 (`12.97%`)** genuine bird recordings as `NOISE` (`12` of which were correctly classified top-1!). Asian Koel (`4/41`), White-throated Kingfisher (`7/23`), and Black Drongo (`6/20`) were disproportionately affected.
- **Validation Cosine Distance Separation:**
  - Known bird `p90 = 0.1822`, correct-bird `p95 = 0.1956`.
  - ESC-50 Fold-4 Environmental+Anthropogenic `p05 = 0.2202`, `p50 = 0.3165`.

### Candidate `v2` Multi-Cue Noise Strategy (`configs/open_set_thresholds_v2.json`)
1. **Never reject solely on low spectral centroid.**
2. **Tonal Coherent Bird Guard:** Recordings with `usable_segments >= 2`, `segment_disagreement <= 0.15`, `calibrated_confidence >= 0.65`, `spectral_flatness < 0.04`, and `cos_dist < 0.22` are protected from `NOISE` rejection (routing borderline prototype distances cleanly to `AMBIGUOUS`).
3. **Multi-Cue Corroboration + Anti-Overconfidence Override:** Reject audio as `NOISE` only when near-silent (`silence >= 85%` with low confidence or ultra-low RMS) OR when acoustic interference (`flatness >= 0.065`, `centroid <= 1300 Hz`, or `silence >= 40%`) is corroborated by out-of-cluster prototype distance (`cos_dist >= 0.205` / `>= 0.24`) and uncertainty (`conf < 0.70`, `margin < 0.45`)—with an explicit extreme-distance (`cos_dist >= 0.34`) override so mechanical engines/sirens with high raw softmax (`0.82–0.93`) are still reliably rejected.

---

## 3. Before-vs-After Independent Test Evaluation (`reports/phase13_evaluation_comparison.json`)

Evaluated strictly once on frozen, untouched test splits after freezing `v2` rules:

| Dataset / Metric | Baseline (`v1`) | Candidate (`v2`) | Change |
|---|---:|---:|---:|
| **`audio_test.csv` (`n=238` Known Bird Audio)** | | | |
| Closed-Set Top-1 Accuracy | 63.03% | 63.03% | 0.00 pp |
| Known Acceptance Rate (`KNOWN`) | 43.70% (104/238) | **49.58% (118/238)** | **+5.88 pp** |
| Accepted Prediction Accuracy | 87.50% | 87.29% | -0.21 pp |
| **Genuine Bird Audio False-NOISE Rate** | **29.83% (71/238)** | **5.46% (13/238)** | **-24.37 pp (-81.7% rel.)** |
| False Unfamiliar Rate | 8.40% (20/238) | 11.76% (28/238) | +3.36 pp |
| **`image_test.csv` (`n=227` Known Bird Images)** | | | |
| Closed-Set Top-1 / Accepted Accuracy | 78.85% / 90.20% | 78.85% / 90.20% | Unchanged |
| Known Acceptance Rate (`KNOWN`) | 67.40% (153/227) | 67.40% (153/227) | Unchanged |
| **ESC-50 Fold-5 `noise_test.csv` (Non-Bird)** | | | |
| All Non-Bird (`n=368`) Exact `NOISE` Rejection | 60.60% (223/368) | **71.20% (262/368)** | **+10.60 pp** |
| All Non-Bird Non-KNOWN Rejection | 98.64% | 97.83% | -0.81 pp |
| **Env + Anthro (`n=144`) Exact `NOISE` Rejection** | **68.06% (98/144)** | **81.25% (117/144)** | **+13.19 pp** |
| Env + Anthro Non-KNOWN Rejection | 98.61% (142/144) | 98.61% (142/144) | Unchanged |
| **Held-Out `unfamiliar_audio_test.csv` (`n=249`)** | | | |
| Unfamiliar Detection Recall (`POTENTIALLY_UNFAMILIAR`) | 13.25% (33/249) | **14.86% (37/249)** | **+1.61 pp** |
| Unfamiliar Audio False-NOISE Rate | 33.73% (84/249) | **6.43% (16/249)** | **-27.30 pp** |
| **Held-Out `unfamiliar_image_test.csv` (`n=200`)** | | | |
| Unfamiliar Detection Recall (`POTENTIALLY_UNFAMILIAR`) | 39.50% (79/200) | 39.50% (79/200) | Unchanged |

### Species-Wise Audio False-NOISE Reduction (`audio_test.csv`, `n=238`)
- `asikoe2`: 13/42 -> **2/42**
- `whtkin2`: 8/27 -> **0/27**
- `houcro1`: 10/21 -> **1/21**
- `tibfly3`: 10/23 -> **2/23**
- `blhori1`: 7/22 -> **1/22**
- `comior1`: 6/23 -> **1/23**
- `bladro1`: 5/18 -> **1/18**
- `putbab1`: 5/23 -> **4/23**
- `ruftre2`: 4/19 -> **1/19**
- `gybpri1`: 3/20 -> **0/20**

### Synthetic Independent Multimodal Pairs (`n=50` Agree + `n=50` Disagree)
> **Disclosure:** These 100 multimodal test cases are **synthetic pairings of independent `image_test` and `audio_test` files** created for fusion stress-testing (`seed=42`); they are **not** simultaneous co-located field captures.
- **Disagreeing pairs (`n=50`):** `AMBIGUOUS` conflict catch rate improved from **34/50 (68.0%) -> 41/50 (82.0%)**, while erroneous resolution to `KNOWN` dropped from **11/50 (22.0%) -> 2/50 (4.0%)**.
- **Same-species pairs (`n=50`):** Audio mistakenly discarded as `NOISE` dropped from **16/50 -> 3/50**, with **0** wrong-species `KNOWN` outputs.

### Reported Case Study Resolution (`inat_157429304_272201776.jpeg` + `XC163887.ogg`)
- **Before (`v1`):** `KNOWN` — `Black Drongo (69.9%)` via `IMAGE_VALID_AUDIO_NON_BIOLOGICAL`.
- **After (`v2`):** `AMBIGUOUS` (`HIGH` priority, `DISAGREE_MULTIMODAL`) — audio rescued (`Asian Koel 78.8%`, `3/3` consistent segments, held as `AMBIGUOUS` with `cos_dist=0.1874`); visual vs acoustic disagreement clearly explained in officer-friendly narrative without claiming discovery or hiding the conflict.

---

## 4. Fusion, Explanation, Frontend & Deployment Verification

- **Quality/Uncertainty Fusion (`src/echoes/fusion/multimodal.py`):** Added `_modality_strength` (combining quality weight, calibrated confidence, top1–top2 separation, and low normalized entropy so differing temperature calibrations cannot bias disagreements), borderline-noise biological conflict detection (`CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE`), and conservative uncertainty discounting on cross-modal conflict. Ecological support never upgrades an uncertain observation to `KNOWN`.
- **Forest-Officer Explanations (`src/echoes/investigation/engine.py`):** Rewrote deterministic explanations (`deterministic_evidence_engine_v2`) to state clearly which modality was accepted, held cautiously, or rejected and why, replacing internal enum strings in prose while preserving all backend API enum schemas.
- **Frontend Copy Update:** Replaced outdated `"SQLite"` descriptions in `frontend/src/pages/DashboardPage.tsx` and `frontend/src/pages/HistoryPage.tsx` with PostgreSQL session storage descriptions; `eslint .` and `vite build` pass.
- **Runtime Memory & Latency Benchmark (`inat_157429304_272201776.jpeg` + `XC163887.ogg` on CPU):**
  - **ONNX Runtime CPU:** `2,695.3 ms` cold+first pair, `262.0 ms` warm pair, **`180.6 MB` RSS** (well within Render Free 512 MB limit).
  - **PyTorch CPU:** `9,611.5 ms` cold+first pair, `236.3 ms` warm pair, `780.4 MB` RSS.
- **Deployment Synchronization:** Synchronized updated `src/echoes/` modules and `configs/open_set_thresholds_v2.json` to `deployment/render/` and `deployment/huggingface-space/` while preserving all 15 HF Hub artifact checksums (`configs/open_set_thresholds.json` unmodified).
