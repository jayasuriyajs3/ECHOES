# ECHOES Phase 4C — Confidence Calibration Report

**Generated:** 2026-12-22T16:36:50.125557+00:00
> **Methodological Note:** Known validation data was also used for early stopping and checkpoint selection; both grouped cross-fitted out-of-fold validation estimates and full-validation final deployment temperatures are reported separately.

Scalar temperature scaling ($p = \text{softmax}(z / T), T > 0$) preserves top-k class rankings and argmax predicted labels identically (`predicted_labels_preserved=True`); it calibrates confidence probabilities and does not alter closed-set accuracy.

## Image Baseline (EfficientNet-B0, n=231)
- **Unique Contributor/Duplicate Groups:** 27 (`5` grouped cross-fitting folds, overlap=`0`)
- **Cross-Fitted Fold Temperatures:** [1.24562, 1.19533, 1.19801, 1.29709, 1.32901] (mean = **1.25301**)
- **Final Deployment Temperature (full validation NLL fit):** **1.25628**
- **Class Rankings Preserved:** OOF=`True`, Full=`True`

| Metric | Uncalibrated (T=1.0) | Cross-Fitted OOF Calibrated | Final Full-Val Calibrated |
|---|---:|---:|---:|
| **Negative Log-Likelihood (NLL)** | 0.56167 | 0.54945 | 0.54364 |
| **Expected Calibration Error (ECE)** | 0.05603 | 0.05157 | 0.05575 |
| **Brier Score** | 0.26215 | 0.25738 | 0.25513 |
| **Accuracy** | 0.80087 | 0.80087 | 0.80087 |
| **Macro F1** | 0.79901 | 0.79901 | 0.79901 |
| **Mean Confidence** | 0.85689 | 0.81729 | 0.81560 |
| **Incorrect High-Conf (`>=0.70`)** | 13 | 8 | 8 |

## Audio Baseline (EfficientNet-B0 MIL, n=239)
- **Unique Contributor/Duplicate Groups:** 14 (`5` grouped cross-fitting folds, overlap=`0`)
- **Cross-Fitted Fold Temperatures:** [2.45354, 1.94734, 2.43896, 2.41989, 2.34279] (mean = **2.3205**)
- **Final Deployment Temperature (full validation NLL fit):** **2.33808**
- **Class Rankings Preserved:** OOF=`True`, Full=`True`

| Metric | Uncalibrated (T=1.0) | Cross-Fitted OOF Calibrated | Final Full-Val Calibrated |
|---|---:|---:|---:|
| **Negative Log-Likelihood (NLL)** | 1.06758 | 0.78047 | 0.75487 |
| **Expected Calibration Error (ECE)** | 0.11584 | 0.03902 | 0.05231 |
| **Brier Score** | 0.34293 | 0.31674 | 0.31553 |
| **Accuracy** | 0.77824 | 0.77824 | 0.77824 |
| **Macro F1** | 0.77034 | 0.77034 | 0.77034 |
| **Mean Confidence** | 0.89408 | 0.75557 | 0.74781 |
| **Incorrect High-Conf (`>=0.70`)** | 29 | 11 | 9 |
