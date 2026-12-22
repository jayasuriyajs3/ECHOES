# ECHOES Phase 4A — Image Baseline Validation Report

**Model:** EfficientNet-B0 (10-class Closed-Set Baseline, ImageNet-1K Pretrained)
**Evaluation Split:** `VALIDATION` ONLY (`n = 231`, zero test or unfamiliar exposure)
**Best Checkpoint Epoch:** 12

## Summary Validation Metrics
- **Accuracy:** 0.8009
- **Balanced Accuracy:** 0.8012
- **Macro F1:** 0.7990
- **Weighted F1:** 0.7987
- **Top-3 Accuracy:** 0.9524
- **Expected Calibration Error (10 bins):** 0.05603
- **Inference Latency:** 19.75 ms/image (cuda)

## Per-Species Validation Metrics
| Species | Common Name | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| `asikoe2` | Asian Koel | 0.7407 | 0.8696 | 0.8000 | 23 |
| `bladro1` | Black Drongo | 0.6316 | 0.5455 | 0.5854 | 22 |
| `blhori1` | Black-hooded Oriole | 0.7727 | 0.7391 | 0.7556 | 23 |
| `comior1` | Common Iora | 0.8000 | 0.8696 | 0.8333 | 23 |
| `gybpri1` | Gray-breasted Prinia | 0.8571 | 0.7826 | 0.8182 | 23 |
| `houcro1` | House Crow | 0.6667 | 0.6400 | 0.6531 | 25 |
| `putbab1` | Puff-throated Babbler | 0.9583 | 1.0000 | 0.9787 | 23 |
| `ruftre2` | Rufous Treepie | 0.7500 | 0.9130 | 0.8235 | 23 |
| `tibfly3` | Tickell's Blue Flycatcher | 0.9444 | 0.7391 | 0.8293 | 23 |
| `whtkin2` | White-throated Kingfisher | 0.9130 | 0.9130 | 0.9130 | 23 |

## Top Confused Species Pairs
- `bladro1` -> `houcro1`: **6**
- `bladro1` -> `asikoe2`: **4**
- `houcro1` -> `bladro1`: **4**
- `blhori1` -> `comior1`: **3**
- `blhori1` -> `ruftre2`: **3**
- `houcro1` -> `asikoe2`: **2**
- `asikoe2` -> `blhori1`: **1**
- `asikoe2` -> `comior1`: **1**

## Quality Subgroup Performance (Validation Only)
- **Clean (`CLEAN`):** n=201, acc=0.806
- **Blurry (`Laplacian < 100`):** n=16, acc=0.875
- **Low-light (`Mean < 45`):** n=4, acc=0.5
- **Incorrect high-confidence (`>=0.70`):** 13
- **Correct low-confidence (`<0.50`):** 3