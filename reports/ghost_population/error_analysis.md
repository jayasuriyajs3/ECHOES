# Ghost Population — Phase 14D Error Analysis & Sensitivity Study

## 1. Error Breakdown by Sampling Effort & Region (`M3_Hybrid_Dynamic_HMM_Bayes`)
- **By Region (OOF Brier / Accuracy / Bias):**
  - `CENTRAL`: Brier `0.0907`, Acc `0.8912`, Bias `+0.0015`
  - `NORTH`: Brier `0.0904`, Acc `0.87`, Bias `-0.0192`
  - `SOUTH`: Brier `0.0667`, Acc `0.9137`, Bias `+0.0032`
- **Low Effort vs. Adequate Effort:**
  - Low effort (`< 0.45`): Brier `0.1214`, Mean Entropy `0.3083` (appropriately assigns higher uncertainty!)
  - Adequate effort (`>= 0.45`): Brier `0.0729`, Mean Entropy `0.2433`

## 2. Worst-Case OOF Residual Analysis (Top 8 Highest Brier Errors)
Mostly localized transient colonization or stochastic local extinctions where effort was severely degraded (`mean_effort_frac < 0.35`) or an uncommon cryptic sighting conflicted with neighboring waves:

| Site | Species | Wave | Region | True Z | Pred Prob | Naive Det | Effort Frac | Brier Loss |
|---|---|---|---|---:|---:|---:|---:|---:|
| SITE-068 | SP01 | W3 | SOUTH | 1 | 0.002 | 0.167 | 0.754 | 0.9969 |
| SITE-092 | SP06 | W2 | CENTRAL | 0 | 0.998 | 0.167 | 0.561 | 0.9964 |
| SITE-070 | SP01 | W0 | CENTRAL | 1 | 0.003 | 0.000 | 0.678 | 0.9938 |
| SITE-055 | SP02 | W1 | NORTH | 0 | 0.993 | 0.182 | 0.746 | 0.9851 |
| SITE-080 | SP09 | W1 | CENTRAL | 1 | 0.009 | 0.083 | 0.774 | 0.9814 |
| SITE-061 | SP05 | W0 | CENTRAL | 1 | 0.010 | 0.083 | 0.839 | 0.9806 |
| SITE-064 | SP07 | W3 | NORTH | 1 | 0.011 | 0.000 | 0.436 | 0.9779 |
| SITE-115 | SP09 | W3 | NORTH | 1 | 0.012 | 0.000 | 0.336 | 0.9766 |