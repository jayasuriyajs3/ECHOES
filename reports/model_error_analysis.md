# ECHOES Phase 4C — Detailed Baseline Error & Quality Sensitivity Analysis

## 1. Uncertainty & Margin Separation (Uncalibrated Validation Predictions)
- **Image (`n=231`, incorrect=`46`):** mean entropy correct=`0.259` vs incorrect=`0.9953`; mean margin correct=`0.8539` vs incorrect=`0.3857`; high-conf (`>=0.70`) errors=`13`, low-conf (`<0.50`) correct=`3`.
- **Audio (`n=239`, incorrect=`53`):** mean entropy correct=`0.1704` vs incorrect=`0.7175`; mean margin correct=`0.8985` vs incorrect=`0.553`; high-conf (`>=0.70`) errors=`29`, low-conf (`<0.50`) correct=`4`.

## 2. Image Quality Sensitivity (Blur & Brightness)
| Blur Bin (`Laplacian Var`) | Count | Accuracy | Mean Confidence |
|---|---:|---:|---:|
| `blurry_<100` | 16 | 0.875 | 0.9165 |
| `moderate_100_500` | 105 | 0.8476 | 0.868 |
| `sharp_500_1500` | 76 | 0.8026 | 0.8578 |
| `very_sharp_>=1500` | 34 | 0.6176 | 0.7925 |

| Brightness Bin (`Mean Luminance`) | Count | Accuracy | Mean Confidence |
|---|---:|---:|---:|
| `dark_<60` | 7 | 0.7143 | 0.8239 |
| `dim_60_110` | 63 | 0.7937 | 0.8687 |
| `normal_110_170` | 134 | 0.8134 | 0.8487 |
| `bright_>=170` | 27 | 0.7778 | 0.8788 |

## 3. Audio Quality Sensitivity (Silence %, Duration & Clipping)
- **Clipping affected (`>=0.1%`):** n=2, accuracy=1.0

| Silence % Bin | Count | Accuracy | Mean Confidence |
|---|---:|---:|---:|
| `low_0_10%` | 185 | 0.7622 | 0.8943 |
| `mod_10_30%` | 17 | 0.7647 | 0.888 |
| `elevated_30_50%` | 12 | 0.9167 | 0.9614 |
| `high_>=50%` | 25 | 0.84 | 0.8646 |

| Duration Bin | Count | Accuracy | Mean Confidence |
|---|---:|---:|---:|
| `short_<5s` | 10 | 0.7 | 0.9089 |
| `medium_5_15s` | 39 | 0.7949 | 0.8834 |
| `long_15_45s` | 122 | 0.7951 | 0.9041 |
| `very_long_>=45s` | 68 | 0.75 | 0.8801 |

## 4. Focus Investigation: Black Drongo (`bladro1`), House Crow (`houcro1`), Common Iora (`comior1`)
### Black Drongo (`bladro1`)
- **Image (`n=22`, acc=`0.5455`):** correct conf=`0.908`, incorrect conf=`0.6562`, blur (correct vs err)=`421.135` vs `1114.628`, confused with `{'houcro1': 6, 'asikoe2': 4}`.
- **Audio (`n=20`, acc=`0.6`):** correct conf=`0.9507`, incorrect conf=`0.7523`, silence % (correct vs err)=`19.7208` vs `10.8313`, duration s (correct vs err)=`42.894` vs `28.0545`, confused with `{'comior1': 3, 'gybpri1': 2, 'houcro1': 1, 'putbab1': 1, 'blhori1': 1}`.
### House Crow (`houcro1`)
- **Image (`n=25`, acc=`0.64`):** correct conf=`0.8533`, incorrect conf=`0.6263`, blur (correct vs err)=`771.6662` vs `1236.2444`, confused with `{'bladro1': 4, 'asikoe2': 2, 'gybpri1': 1, 'blhori1': 1, 'ruftre2': 1}`.
- **Audio (`n=21`, acc=`0.7143`):** correct conf=`0.9681`, incorrect conf=`0.5988`, silence % (correct vs err)=`4.5133` vs `5.9733`, duration s (correct vs err)=`28.8161` vs `38.1985`, confused with `{'blhori1': 3, 'bladro1': 2, 'ruftre2': 1}`.
### Common Iora (`comior1`)
- **Image (`n=23`, acc=`0.8696`):** correct conf=`0.9133`, incorrect conf=`0.5734`, blur (correct vs err)=`725.347` vs `974.3267`, confused with `{'bladro1': 1, 'blhori1': 1, 'asikoe2': 1}`.
- **Audio (`n=26`, acc=`0.5769`):** correct conf=`0.8442`, incorrect conf=`0.6818`, silence % (correct vs err)=`0.7073` vs `5.6018`, duration s (correct vs err)=`35.3068` vs `48.5891`, confused with `{'blhori1': 4, 'bladro1': 3, 'putbab1': 2, 'whtkin2': 1, 'gybpri1': 1}`.

## 5. Cross-Modal Complementary Comparison (`baseline_comparison.csv`)
| Species | Image F1 | Audio F1 | Audio - Image | Stronger Modality |
|---|---:|---:|---:|---|
| `asikoe2` (Asian Koel) | 0.8000 | 0.9136 | +0.1136 | AUDIO |
| `bladro1` (Black Drongo) | 0.5854 | 0.6154 | +0.0300 | AUDIO |
| `blhori1` (Black-hooded Oriole) | 0.7556 | 0.7843 | +0.0287 | AUDIO |
| `comior1` (Common Iora) | 0.8333 | 0.5556 | -0.2777 | IMAGE |
| `gybpri1` (Gray-breasted Prinia) | 0.8182 | 0.8750 | +0.0568 | AUDIO |
| `houcro1` (House Crow) | 0.6531 | 0.7317 | +0.0786 | AUDIO |
| `putbab1` (Puff-throated Babbler) | 0.9787 | 0.7442 | -0.2345 | IMAGE |
| `ruftre2` (Rufous Treepie) | 0.8235 | 0.8500 | +0.0265 | AUDIO |
| `tibfly3` (Tickell's Blue Flycatcher) | 0.8293 | 0.8718 | +0.0425 | AUDIO |
| `whtkin2` (White-throated Kingfisher) | 0.9130 | 0.7619 | -0.1511 | IMAGE |