"""Model 1: Simple Baseline — Naive Effort/Score Logistic Regression without Firmware Calibration or HMM."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASELINE_FEATURES: list[str] = [
    "naive_rep_rate",
    "mean_model_score",
    "max_model_score",
    "mean_effort_frac",
]


class BaselineOccupancyModel:
    """Simple transparent baseline predicting species presence purely from uncalibrated naive detection summaries."""

    name = "M1_Simple_Baseline_Logistic"

    def __init__(self, c_reg: float = 1.0, seed: int = 2026) -> None:
        self.pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_reg, max_iter=1000, random_state=seed)),
            ]
        )

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "BaselineOccupancyModel":
        self.pipe.fit(df[BASELINE_FEATURES], y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(df[BASELINE_FEATURES])[:, 1]
