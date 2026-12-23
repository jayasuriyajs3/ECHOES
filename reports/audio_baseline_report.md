# ECHOES Phase 4B — Audio Baseline Validation Report

**Model:** EfficientNet-B0 1-Channel Log-Mel MIL (`topk_mean`)
**Evaluation Split:** `VALIDATION` ONLY (`n = 239` recordings, `2012` non-silent/fallback segments)
**Best Checkpoint Epoch:** 20

## Recording-Level Validation Metrics
- **Recording Accuracy:** 0.7782
- **Balanced Accuracy:** 0.7718
- **Macro F1:** 0.7703
- **Weighted F1:** 0.7788
- **Top-3 Accuracy:** 0.9205
- **Expected Calibration Error (10 bins):** 0.11584
- **Inference Latency:** 26.09 ms/recording (cuda)
- **Weak-Label Segment Match Rate (informational only; not ground-truth accuracy):** 0.5770

## Per-Species Recording-Level Metrics
| Species | Common Name | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| `asikoe2` | Asian Koel | 0.9250 | 0.9024 | 0.9136 | 41 |
| `bladro1` | Black Drongo | 0.6316 | 0.6000 | 0.6154 | 20 |
| `blhori1` | Black-hooded Oriole | 0.6667 | 0.9524 | 0.7843 | 21 |
| `comior1` | Common Iora | 0.5357 | 0.5769 | 0.5556 | 26 |
| `gybpri1` | Gray-breasted Prinia | 0.8400 | 0.9130 | 0.8750 | 23 |
| `houcro1` | House Crow | 0.7500 | 0.7143 | 0.7317 | 21 |
| `putbab1` | Puff-throated Babbler | 0.8000 | 0.6957 | 0.7442 | 23 |
| `ruftre2` | Rufous Treepie | 0.8095 | 0.8947 | 0.8500 | 19 |
| `tibfly3` | Tickell's Blue Flycatcher | 1.0000 | 0.7727 | 0.8718 | 22 |
| `whtkin2` | White-throated Kingfisher | 0.8421 | 0.6957 | 0.7619 | 23 |

## Top Confused Species Pairs
- `comior1` -> `blhori1`: **4**
- `putbab1` -> `comior1`: **4**
- `tibfly3` -> `comior1`: **4**
- `bladro1` -> `comior1`: **3**
- `comior1` -> `bladro1`: **3**
- `houcro1` -> `blhori1`: **3**
- `whtkin2` -> `asikoe2`: **3**
- `asikoe2` -> `houcro1`: **2**

## Subgroup Error Diagnostics (Recording-Level)
- **clean:** n=201, acc=0.7711, mean_conf=0.8995
- **high_silence_gt_50pct:** n=25, acc=0.84, mean_conf=0.8646
- **clipping_detected:** n=2, acc=1.0, mean_conf=0.6667
- **short_lt_5s:** n=10, acc=0.7, mean_conf=0.9089
- **multiple_annotated_species:** n=34, acc=0.8235, mean_conf=0.9238
- **low_rating_lt_3:** n=15, acc=0.6667, mean_conf=0.8614