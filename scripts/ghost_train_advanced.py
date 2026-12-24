"""Phase 14C — Train and strictly site-CV validate Model 2 (Detector GBDT) & Model 3 (Hybrid Dynamic HMM-Bayes)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config
from ghost_population.evaluation.metrics import evaluate_occupancy_predictions, make_site_folds
from ghost_population.models.hmm_bayes import DynamicHMMEnsembleModel
from ghost_population.models.occupancy_ml import ImprovedOccupancyMLModel


def main() -> int:
    t0 = time.perf_counter()
    proc = psutil.Process()
    cfg = load_ghost_config()
    seed = int(cfg["seed"])
    n_folds = int(cfg["validation"]["n_folds"])
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    art_dir = PROJECT_ROOT / cfg["paths"]["artifacts_dir"]
    out_dir = PROJECT_ROOT / cfg["paths"]["outputs_dir"]
    art_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_pickle(cache_dir / "site_wave_panel.pkl")
    rep_df = pd.read_pickle(cache_dir / "replicate_features.pkl")
    cal = panel[panel["partition"] == "CAL"].copy().reset_index(drop=True)
    folds = make_site_folds(cal, n_splits=n_folds, seed=seed)

    # Bounded hyperparameter tuning strictly over CAL 5-fold CV (zero BLIND exposure)
    best_cfg = {"llr_shrinkage": 0.20, "hmm_weight": 0.20, "log_loss": 999.0}
    tuning_trials = []
    for shrink in (0.14, 0.22, 0.32):
        for w_hmm in (0.0, 0.20, 0.40):
            trial_oof = np.zeros(len(cal), dtype=float)
            for f in range(n_folds):
                tr_panel = cal.loc[folds != f].copy()
                va_panel = cal.loc[folds == f].copy()
                tr_sites = set(tr_panel["site_id"].unique())
                va_sites = set(va_panel["site_id"].unique())
                m3 = DynamicHMMEnsembleModel(llr_shrinkage=shrink, hmm_weight=w_hmm, n_bootstrap=4, seed=seed + f)
                m3.fit(tr_panel, rep_df[rep_df["site_id"].isin(tr_sites)])
                det_va = m3.predict_detailed(va_panel, rep_df[rep_df["site_id"].isin(va_sites)])
                trial_oof[folds == f] = det_va["pred_prob"].to_numpy()
            tm = evaluate_occupancy_predictions(cal, trial_oof)
            tuning_trials.append({"llr_shrinkage": shrink, "hmm_weight": w_hmm, "log_loss": tm["log_loss"], "brier_score": tm["brier_score"], "ece": tm["ece"], "roc_auc": tm["roc_auc"], "trend_mae": tm["region_wave_trend_mae"]})
            if tm["log_loss"] < best_cfg["log_loss"]:
                best_cfg = {"llr_shrinkage": shrink, "hmm_weight": w_hmm, "log_loss": tm["log_loss"]}

    # Run final exact 5-fold CV capturing M2, pure M3_HMM_Only (ablation), and M3_Hybrid with full bootstrap uncertainty
    oof_m2 = np.zeros(len(cal), dtype=float)
    oof_hmm = np.zeros(len(cal), dtype=float)
    oof_frames = []
    m2_inf_sec = 0.0
    m3_inf_sec = 0.0

    for f in range(n_folds):
        tr_panel = cal.loc[folds != f].copy()
        va_panel = cal.loc[folds == f].copy()
        tr_sites = set(tr_panel["site_id"].unique())
        va_sites = set(va_panel["site_id"].unique())
        tr_rep = rep_df[rep_df["site_id"].isin(tr_sites)]
        va_rep = rep_df[rep_df["site_id"].isin(va_sites)]

        m2 = ImprovedOccupancyMLModel(seed=seed + f)
        m2.fit(tr_panel, tr_rep)
        t1 = time.perf_counter()
        p_m2, _ = m2.predict_proba(va_panel, va_rep)
        m2_inf_sec += time.perf_counter() - t1
        oof_m2[folds == f] = p_m2

        m3 = DynamicHMMEnsembleModel(
            llr_shrinkage=best_cfg["llr_shrinkage"],
            hmm_weight=best_cfg["hmm_weight"],
            n_bootstrap=15,
            seed=seed + f,
        )
        m3.fit(tr_panel, tr_rep)
        t2 = time.perf_counter()
        det_va = m3.predict_detailed(va_panel, va_rep)
        m3_inf_sec += time.perf_counter() - t2
        det_va["fold"] = f
        oof_frames.append(det_va)
        oof_hmm[folds == f] = det_va["hmm_prob"].to_numpy()

    oof_full = pd.concat(oof_frames, ignore_index=True).sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)
    # Reorder cal to match exact sort order of oof_full
    cal_sorted = cal.sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)

    m2_metrics = evaluate_occupancy_predictions(cal, oof_m2)
    hmm_metrics = evaluate_occupancy_predictions(cal_sorted, oof_full["hmm_prob"].to_numpy())
    m3_metrics = evaluate_occupancy_predictions(cal_sorted, oof_full["pred_prob"].to_numpy())

    # Fit final full CAL models strictly on 60 CAL sites for blind inference & artifact archiving
    cal_sites = set(cal["site_id"].unique())
    cal_rep = rep_df[rep_df["site_id"].isin(cal_sites)]
    final_m2 = ImprovedOccupancyMLModel(seed=seed).fit(cal, cal_rep)
    final_m3 = DynamicHMMEnsembleModel(
        llr_shrinkage=best_cfg["llr_shrinkage"],
        hmm_weight=best_cfg["hmm_weight"],
        n_bootstrap=15,
        seed=seed,
    ).fit(cal, cal_rep)

    with (art_dir / "model2_occupancy_ml.pkl").open("wb") as fh:
        pickle.dump(final_m2, fh)
    with (art_dir / "model3_hybrid_hmm.pkl").open("wb") as fh:
        pickle.dump(final_m3, fh)

    oof_m2_df = cal[["site_id", "species_id", "wave", "region", "occupied"]].copy()
    oof_m2_df["pred_prob"] = oof_m2
    oof_m2_df["fold"] = folds
    oof_m2_df.to_pickle(out_dir / "oof_model2_gbdt.pkl")
    oof_full.to_pickle(out_dir / "oof_model3_hybrid.pkl")

    summary = {
        "best_hyperparams": best_cfg,
        "tuning_trials": tuning_trials,
        "m2_metrics": m2_metrics,
        "hmm_only_ablation_metrics": hmm_metrics,
        "m3_metrics": m3_metrics,
        "total_elapsed_seconds": round(time.perf_counter() - t0, 3),
        "m2_cv_inference_seconds": round(m2_inf_sec, 4),
        "m3_cv_inference_seconds": round(m3_inf_sec, 4),
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
    }
    (out_dir / "metrics_advanced_models.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("M2_GBDT:", m2_metrics["log_loss"], m2_metrics["brier_score"], m2_metrics["roc_auc"], m2_metrics["region_wave_trend_mae"])
    print("M3_HMM_ABL:", hmm_metrics["log_loss"], hmm_metrics["brier_score"], hmm_metrics["roc_auc"], hmm_metrics["region_wave_trend_mae"])
    print("M3_HYBRID:", m3_metrics["log_loss"], m3_metrics["brier_score"], m3_metrics["roc_auc"], m3_metrics["region_wave_trend_mae"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
