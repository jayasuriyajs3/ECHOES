"""Model 3: Dynamic Hidden Markov Occupancy Smoother (Forward-Backward Bayes) + Hybrid Calibrated Ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ghost_population.models.occupancy_ml import ImprovedOccupancyMLModel
from ghost_population.preprocessing.transformations import safe_logit, shannon_entropy_binary

HMM_ENV_NUM_COLS: list[str] = [
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
    "delta_canopy_w0",
    "delta_frag_w0",
    "delta_disturb_w0",
    "delta_water_w0",
    "step_delta_canopy",
    "step_delta_frag",
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "wave_idx",
]
HMM_ENV_CAT_COLS: list[str] = ["species_id", "region", "guild"]


class _SafeConstantOrPipe:
    """Wraps a sklearn classifier with constant probability fallback if a subset has only 1 target class."""

    def __init__(self, pipe: Pipeline) -> None:
        self.pipe = pipe
        self.const_prob: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "_SafeConstantOrPipe":
        uniq = np.unique(y.astype(int))
        if len(uniq) < 2:
            self.const_prob = float(np.clip(uniq[0] if len(uniq) else 0.5, 1e-4, 1.0 - 1e-4))
        else:
            self.const_prob = None
            self.pipe.fit(X, y.astype(int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.const_prob is not None:
            p = np.full(len(X), self.const_prob, dtype=float)
            return np.column_stack([1.0 - p, p])
        return self.pipe.predict_proba(X)


class DynamicMarkovOccupancyFilter:
    """Exact 4-wave Forward-Backward Hidden Markov Model over binary occupancy Z_t in {0, 1}.

    Parameters (initial prior P(Z_0=1), persistence P(Z_t=1|Z_{t-1}=1), colonization P(Z_t=1|Z_{t-1}=0))
    are learned purely from CAL training trajectories, while emissions come from calibrated replicate LLR sums.
    """

    def __init__(self, llr_shrinkage: float = 0.20, llr_cap: float = 6.0, seed: int = 2026) -> None:
        self.llr_shrinkage = llr_shrinkage
        self.llr_cap = llr_cap
        self.seed = seed
        self._init_pipe = _SafeConstantOrPipe(self._make_env_pipe(c_reg=0.4))
        self._persist_pipe = _SafeConstantOrPipe(self._make_env_pipe(c_reg=0.4))
        self._colonize_pipe = _SafeConstantOrPipe(self._make_env_pipe(c_reg=0.4))

    def _make_env_pipe(self, c_reg: float) -> Pipeline:
        pre = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), HMM_ENV_NUM_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), HMM_ENV_CAT_COLS),
            ]
        )
        return Pipeline([("pre", pre), ("clf", LogisticRegression(C=c_reg, max_iter=1000, random_state=self.seed))])

    def fit(self, enriched_train_panel: pd.DataFrame) -> "DynamicMarkovOccupancyFilter":
        df = enriched_train_panel.sort_values(["site_id", "species_id", "wave_idx"]).copy()
        w0 = df[df["wave"] == "W0"]
        self._init_pipe.fit(w0[HMM_ENV_NUM_COLS + HMM_ENV_CAT_COLS], w0["occupied"].astype(int))

        df["prev_occupied"] = df.groupby(["site_id", "species_id"])["occupied"].shift(1)
        trans = df[df["prev_occupied"].notna()].copy()
        tr1 = trans[trans["prev_occupied"] == 1]
        tr0 = trans[trans["prev_occupied"] == 0]
        self._persist_pipe.fit(tr1[HMM_ENV_NUM_COLS + HMM_ENV_CAT_COLS], tr1["occupied"].astype(int))
        self._colonize_pipe.fit(tr0[HMM_ENV_NUM_COLS + HMM_ENV_CAT_COLS], tr0["occupied"].astype(int))
        return self

    def infer_marginal_posteriors(self, enriched_panel: pd.DataFrame) -> pd.DataFrame:
        """Run exact forward-backward sum-product over W0..W3 returning forward filter & full smoother probs."""
        df = enriched_panel.sort_values(["site_id", "species_id", "wave_idx"]).copy()
        feats = df[HMM_ENV_NUM_COLS + HMM_ENV_CAT_COLS]
        p_init_all = np.clip(self._init_pipe.predict_proba(feats)[:, 1], 1e-4, 1.0 - 1e-4)
        p_per_all = np.clip(self._persist_pipe.predict_proba(feats)[:, 1], 1e-4, 1.0 - 1e-4)
        p_col_all = np.clip(self._colonize_pipe.predict_proba(feats)[:, 1], 1e-4, 1.0 - 1e-4)

        df["_p_init"] = p_init_all
        df["_p_per"] = p_per_all
        df["_p_col"] = p_col_all
        df["_scaled_llr"] = np.clip(df["bayes_llr_sum"].to_numpy() * self.llr_shrinkage, -self.llr_cap, self.llr_cap)

        # Reshape vectorized over N trajectories x T=4 waves
        n_traj = len(df) // 4
        if n_traj * 4 != len(df):
            raise ValueError("Panel trajectories must contain all 4 waves W0..W3 per (site_id, species_id).")

        p_init = df["_p_init"].to_numpy().reshape(n_traj, 4)[:, 0]
        p_per = df["_p_per"].to_numpy().reshape(n_traj, 4)
        p_col = df["_p_col"].to_numpy().reshape(n_traj, 4)
        llr = df["_scaled_llr"].to_numpy().reshape(n_traj, 4)

        # Emission likelihood weights: [L(Z=0), L(Z=1)] proportional to [1, exp(llr)] normalized cleanly in log space
        emit_log = np.zeros((n_traj, 4, 2), dtype=float)
        emit_log[:, :, 1] = llr
        emit_log -= emit_log.max(axis=2, keepdims=True)
        emit = np.exp(emit_log)

        # Forward pass alpha[i, t, state]
        alpha = np.zeros((n_traj, 4, 2), dtype=float)
        alpha[:, 0, 0] = (1.0 - p_init) * emit[:, 0, 0]
        alpha[:, 0, 1] = p_init * emit[:, 0, 1]
        alpha[:, 0, :] /= np.maximum(alpha[:, 0, :].sum(axis=1, keepdims=True), 1e-12)

        for t in range(1, 4):
            # Transition probs at step t: P(Z_t=1|Z_{t-1}=0)=p_col[:,t], P(Z_t=1|Z_{t-1}=1)=p_per[:,t]
            a0 = alpha[:, t - 1, 0]
            a1 = alpha[:, t - 1, 1]
            pred0 = a0 * (1.0 - p_col[:, t]) + a1 * (1.0 - p_per[:, t])
            pred1 = a0 * p_col[:, t] + a1 * p_per[:, t]
            alpha[:, t, 0] = pred0 * emit[:, t, 0]
            alpha[:, t, 1] = pred1 * emit[:, t, 1]
            alpha[:, t, :] /= np.maximum(alpha[:, t, :].sum(axis=1, keepdims=True), 1e-12)

        # Backward pass beta[i, t, state]
        beta = np.ones((n_traj, 4, 2), dtype=float)
        for t in range(2, -1, -1):
            b0_next = beta[:, t + 1, 0] * emit[:, t + 1, 0]
            b1_next = beta[:, t + 1, 1] * emit[:, t + 1, 1]
            beta[:, t, 0] = (1.0 - p_col[:, t + 1]) * b0_next + p_col[:, t + 1] * b1_next
            beta[:, t, 1] = (1.0 - p_per[:, t + 1]) * b0_next + p_per[:, t + 1] * b1_next
            beta[:, t, :] /= np.maximum(beta[:, t, :].sum(axis=1, keepdims=True), 1e-12)

        post = alpha * beta
        post /= np.maximum(post.sum(axis=2, keepdims=True), 1e-12)

        df["hmm_prior_prob"] = np.where(df["wave_idx"] == 0, df["_p_init"], np.nan)
        df["hmm_forward_prob"] = alpha[:, :, 1].reshape(-1)
        df["hmm_posterior_prob"] = post[:, :, 1].reshape(-1)
        return df.drop(columns=["_p_init", "_p_per", "_p_col", "_scaled_llr"])


class DynamicHMMEnsembleModel:
    """Model 3: Hybrid Forward-Backward Dynamic HMM + Calibrated Habitat GBDT + Temporal Lag Context."""

    name = "M3_Hybrid_Dynamic_HMM_Bayes"

    def __init__(
        self,
        llr_shrinkage: float = 0.20,
        hmm_weight: float = 0.20,
        n_bootstrap: int = 12,
        seed: int = 2026,
    ) -> None:
        self.llr_shrinkage = llr_shrinkage
        self.hmm_weight = hmm_weight
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.m2 = ImprovedOccupancyMLModel(seed=seed)
        self.hmm = DynamicMarkovOccupancyFilter(llr_shrinkage=llr_shrinkage, llr_cap=6.0, seed=seed)
        self.meta_clf = LogisticRegression(C=0.25, max_iter=1000, random_state=seed)
        self.boot_clfs: list[LogisticRegression] = []

    @staticmethod
    def _meta_matrix(df: pd.DataFrame, m2_prob: np.ndarray, hmm_prob: np.ndarray) -> np.ndarray:
        work = df[["site_id", "species_id", "wave_idx"]].copy()
        work["m2_logit"] = safe_logit(m2_prob)
        work = work.sort_values(["site_id", "species_id", "wave_idx"])
        grp = work.groupby(["site_id", "species_id"])["m2_logit"]
        prev_logit = grp.shift(1).fillna(work["m2_logit"]).to_numpy()
        next_logit = grp.shift(-1).fillna(work["m2_logit"]).to_numpy()
        return np.column_stack(
            [
                safe_logit(hmm_prob),
                work["m2_logit"].to_numpy(),
                prev_logit,
                next_logit,
                safe_logit(np.clip(df["hmm_forward_prob"].to_numpy(), 1e-4, 1.0 - 1e-4)),
                df["operational_fraction"].fillna(0.5).to_numpy(),
                df["f2_fraction"].fillna(0.0).to_numpy(),
            ]
        )

    def fit(self, train_panel: pd.DataFrame, train_rep: pd.DataFrame) -> "DynamicHMMEnsembleModel":
        self.m2.fit(train_panel, train_rep)
        p_m2, enriched = self.m2.predict_proba(train_panel, train_rep)
        self.hmm.fit(enriched)
        with_hmm = self.hmm.infer_marginal_posteriors(enriched)

        y = with_hmm["occupied"].astype(int).to_numpy()
        X_meta = self._meta_matrix(with_hmm, p_m2, with_hmm["hmm_posterior_prob"].to_numpy())
        self.meta_clf.fit(X_meta, y)

        # Site-level cluster bootstrap for genuine epistemic uncertainty intervals
        rng = np.random.default_rng(self.seed)
        unique_sites = with_hmm["site_id"].unique()
        self.boot_clfs = []
        for _ in range(self.n_bootstrap):
            sampled_sites = rng.choice(unique_sites, size=len(unique_sites), replace=True)
            idx_list = []
            site_groups = with_hmm.groupby("site_id").indices
            for sid in sampled_sites:
                idx_list.append(site_groups[sid])
            b_idx = np.concatenate(idx_list)
            clf_b = LogisticRegression(C=0.25, max_iter=500, random_state=int(rng.integers(0, 10000)))
            clf_b.fit(X_meta[b_idx], y[b_idx])
            self.boot_clfs.append(clf_b)
        return self

    def predict_detailed(self, panel_df: pd.DataFrame, rep_df: pd.DataFrame) -> pd.DataFrame:
        """Predict HMM posterior, M2 GBDT posterior, Hybrid ensemble probability, entropy, and bootstrap CI."""
        p_m2, enriched = self.m2.predict_proba(panel_df, rep_df)
        with_hmm = self.hmm.infer_marginal_posteriors(enriched)
        # Re-align p_m2 to exact with_hmm row order
        key_order = enriched.sort_values(["site_id", "species_id", "wave_idx"]).index
        m2_aligned = enriched.assign(_p=p_m2).sort_values(["site_id", "species_id", "wave_idx"])["_p"].to_numpy()
        _ = key_order
        p_hmm = with_hmm["hmm_posterior_prob"].to_numpy()

        X_meta = self._meta_matrix(with_hmm, m2_aligned, p_hmm)
        p_meta = self.meta_clf.predict_proba(X_meta)[:, 1]
        p_hybrid = np.clip(self.hmm_weight * p_hmm + (1.0 - self.hmm_weight) * p_meta, 1e-6, 1.0 - 1e-6)

        boot_preds = np.column_stack([clf.predict_proba(X_meta)[:, 1] for clf in self.boot_clfs])
        p_std = np.std(boot_preds, axis=1)
        ci_low = np.clip(p_hybrid - 1.96 * p_std, 0.0, 1.0)
        ci_high = np.clip(p_hybrid + 1.96 * p_std, 0.0, 1.0)

        out = with_hmm.copy()
        out["m2_prob"] = m2_aligned
        out["hmm_prob"] = p_hmm
        out["pred_prob"] = p_hybrid
        out["posterior_std"] = p_std
        out["ci95_low"] = ci_low
        out["ci95_high"] = ci_high
        out["entropy_nats"] = shannon_entropy_binary(p_hybrid)
        return out
