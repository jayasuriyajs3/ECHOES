"""Model 2: Improved Scientific Occupancy Model — Fold-Isolated Replicate Sensor Calibrator + Habitat GBDT."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ReplicateSensorCalibrator:
    """Estimates calibrated replicate Bayes Log-Likelihood Ratios P(y_r | Z=1, X_r) / P(y_r | Z=0, X_r).

    Strictly fits ONLY on operational replicates within permitted training sites so firmware (F1/F2),
    diel timing, effort, noise/obstruction/rain, and species detectability are deconfounded cleanly.
    """

    NUM_COLS = [
        "model_score",
        "score_logit",
        "log1p_events",
        "reported_detection",
        "is_f2",
        "is_audio",
        "effort_clean",
        "sensor_degradation",
        "modality_suitability",
        "diel_alignment",
        "f2_x_score",
        "f2_x_rep",
        "eff_x_score",
        "diel_x_score",
    ]
    CAT_COLS = ["species_id", "firmware", "modality", "time_of_day"]

    def __init__(self, c_reg: float = 0.5, seed: int = 2026) -> None:
        self.c_reg = c_reg
        self.seed = seed
        self.prior_log_odds: float = 0.0
        self.pipe: Pipeline | None = None

    @staticmethod
    def _prep(rep_df: pd.DataFrame) -> pd.DataFrame:
        out = rep_df.copy()
        scr = out["model_score"].fillna(0.2)
        rep = out["reported_detection"].fillna(0.0)
        out["f2_x_score"] = out["is_f2"] * scr
        out["f2_x_rep"] = out["is_f2"] * rep
        out["eff_x_score"] = out["effort_clean"] * scr
        out["diel_x_score"] = out["diel_alignment"] * scr
        return out

    def fit(self, train_rep: pd.DataFrame, train_targets: pd.DataFrame) -> "ReplicateSensorCalibrator":
        op = train_rep[train_rep["is_operational"]].merge(
            train_targets[["site_id", "species_id", "wave", "occupied"]],
            on=["site_id", "species_id", "wave"],
            how="inner",
        )
        y = op["occupied"].astype(int).to_numpy()
        p1 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        self.prior_log_odds = float(np.log(p1 / (1.0 - p1)))

        pre = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                    self.NUM_COLS,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.CAT_COLS),
            ]
        )
        self.pipe = Pipeline(
            [
                ("pre", pre),
                ("clf", LogisticRegression(C=self.c_reg, max_iter=1000, random_state=self.seed)),
            ]
        )
        self.pipe.fit(self._prep(op), y)
        return self

    def aggregate_llr_features(self, rep_df: pd.DataFrame) -> pd.DataFrame:
        """Compute replicate-level Bayes LLR and aggregate cleanly to (site_id, species_id, wave)."""
        assert self.pipe is not None, "ReplicateSensorCalibrator must be fitted first"
        work = rep_df[["site_id", "species_id", "wave", "firmware", "modality", "is_operational"]].copy()
        work["rep_llr"] = 0.0
        op_mask = rep_df["is_operational"].to_numpy()
        if op_mask.any():
            probs = self.pipe.predict_proba(self._prep(rep_df.loc[op_mask]))[:, 1]
            probs = np.clip(probs, 1e-4, 1.0 - 1e-4)
            # Bayes rule: logit(P(Z=1|obs)) - logit(P(Z=1)) = log LLR(obs | Z)
            llr = np.log(probs / (1.0 - probs)) - self.prior_log_odds
            work.loc[op_mask, "rep_llr"] = np.clip(llr, -5.0, 5.0)

        work["op_llr"] = np.where(work["is_operational"], work["rep_llr"], np.nan)
        work["f1_llr"] = np.where(work["is_operational"] & (work["firmware"] == "F1"), work["rep_llr"], np.nan)
        work["f2_llr"] = np.where(work["is_operational"] & (work["firmware"] == "F2"), work["rep_llr"], np.nan)
        work["aud_llr"] = np.where(work["is_operational"] & (work["modality"] == "audio"), work["rep_llr"], np.nan)
        work["cam_llr"] = np.where(work["is_operational"] & (work["modality"] == "camera"), work["rep_llr"], np.nan)

        agg = work.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
            bayes_llr_sum=("rep_llr", "sum"),
            bayes_llr_mean=("op_llr", "mean"),
            bayes_llr_max=("op_llr", "max"),
            bayes_llr_pos_sum=("op_llr", lambda s: float(np.nansum(np.maximum(s.fillna(0.0), 0.0)))),
            bayes_llr_f1_sum=("f1_llr", lambda s: float(np.nansum(s))),
            bayes_llr_f2_sum=("f2_llr", lambda s: float(np.nansum(s))),
            bayes_llr_aud_sum=("aud_llr", lambda s: float(np.nansum(s))),
            bayes_llr_cam_sum=("cam_llr", lambda s: float(np.nansum(s))),
        )
        for c in (
            "bayes_llr_mean",
            "bayes_llr_max",
            "bayes_llr_pos_sum",
            "bayes_llr_f1_sum",
            "bayes_llr_f2_sum",
            "bayes_llr_aud_sum",
            "bayes_llr_cam_sum",
        ):
            agg[c] = agg[c].fillna(0.0)
        return agg


OCCUPANCY_ML_NUM_COLS: list[str] = [
    "bayes_llr_sum",
    "bayes_llr_mean",
    "bayes_llr_max",
    "bayes_llr_pos_sum",
    "bayes_llr_f1_sum",
    "bayes_llr_f2_sum",
    "bayes_llr_aud_sum",
    "bayes_llr_cam_sum",
    "quality_weighted_score",
    "quality_weighted_rep_rate",
    "effort_weighted_rep_rate",
    "mean_effort_frac",
    "operational_fraction",
    "f2_fraction",
    "mean_degradation",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "delta_canopy_w0",
    "delta_frag_w0",
    "delta_disturb_w0",
    "delta_water_w0",
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "audio_suitability",
    "camera_suitability",
    "wave_idx",
]
OCCUPANCY_ML_CAT_COLS: list[str] = ["species_id", "region", "guild"]


class ImprovedOccupancyMLModel:
    """Model 2: Hierarchical Replicate Sensor Calibrator + Habitat-Coupled Gradient Boosted Occupancy."""

    name = "M2_Calibrated_Detector_GBDT"

    def __init__(
        self,
        max_iter: int = 120,
        learning_rate: float = 0.05,
        max_leaf_nodes: int = 15,
        l2_regularization: float = 2.0,
        blend_lr: float = 0.35,
        seed: int = 2026,
    ) -> None:
        self.calibrator = ReplicateSensorCalibrator(c_reg=0.5, seed=seed)
        self.blend_lr = blend_lr
        self.seed = seed
        self.pre = ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median"), OCCUPANCY_ML_NUM_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), OCCUPANCY_ML_CAT_COLS),
            ]
        )
        self.gbdt = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=25,
            l2_regularization=l2_regularization,
            random_state=seed,
        )
        self.lr = Pipeline(
            [
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.3, max_iter=1000, random_state=seed)),
            ]
        )

    def _enrich(self, panel_df: pd.DataFrame, rep_df: pd.DataFrame) -> pd.DataFrame:
        sub_sites = set(panel_df["site_id"].unique())
        sub_rep = rep_df[rep_df["site_id"].isin(sub_sites)]
        llr_df = self.calibrator.aggregate_llr_features(sub_rep)
        return panel_df.merge(llr_df, on=["site_id", "species_id", "wave"], how="left")

    def fit(self, train_panel: pd.DataFrame, train_rep: pd.DataFrame) -> "ImprovedOccupancyMLModel":
        self.calibrator.fit(train_rep, train_panel)
        enriched = self._enrich(train_panel, train_rep)
        X = self.pre.fit_transform(enriched[OCCUPANCY_ML_NUM_COLS + OCCUPANCY_ML_CAT_COLS])
        y = enriched["occupied"].astype(int).to_numpy()
        self.gbdt.fit(X, y)
        self.lr.fit(X, y)
        return self

    def predict_proba(self, panel_df: pd.DataFrame, rep_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        enriched = self._enrich(panel_df, rep_df)
        X = self.pre.transform(enriched[OCCUPANCY_ML_NUM_COLS + OCCUPANCY_ML_CAT_COLS])
        p_gb = self.gbdt.predict_proba(X)[:, 1]
        p_lr = self.lr.predict_proba(X)[:, 1]
        prob = (1.0 - self.blend_lr) * p_gb + self.blend_lr * p_lr
        return np.clip(prob, 1e-6, 1.0 - 1e-6), enriched
