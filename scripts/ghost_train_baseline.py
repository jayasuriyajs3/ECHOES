"""Phase 14C — Train and cross-validate Model 1 (Simple Baseline Logistic Regression)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config
from ghost_population.evaluation.metrics import evaluate_occupancy_predictions, make_site_folds
from ghost_population.models.baseline import BaselineOccupancyModel


def main() -> int:
    t0 = time.perf_counter()
    proc = psutil.Process()
    cfg = load_ghost_config()
    seed = int(cfg["seed"])
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    art_dir = PROJECT_ROOT / cfg["paths"]["artifacts_dir"]
    out_dir = PROJECT_ROOT / cfg["paths"]["outputs_dir"]
    art_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_pickle(cache_dir / "site_wave_panel.pkl")
    cal = panel[panel["partition"] == "CAL"].copy().reset_index(drop=True)
    folds = make_site_folds(cal, n_splits=int(cfg["validation"]["n_folds"]), seed=seed)

    oof = np.zeros(len(cal), dtype=float)
    t_inf_start = 0.0
    inf_elapsed = 0.0
    for f in range(int(cfg["validation"]["n_folds"])):
        tr_mask = folds != f
        va_mask = folds == f
        m = BaselineOccupancyModel(c_reg=1.0, seed=seed)
        m.fit(cal.loc[tr_mask], cal.loc[tr_mask, "occupied"].astype(int).to_numpy())
        t1 = time.perf_counter()
        oof[va_mask] = m.predict_proba(cal.loc[va_mask])
        inf_elapsed += time.perf_counter() - t1

    # Fit full CAL baseline artifact cleanly
    full_model = BaselineOccupancyModel(c_reg=1.0, seed=seed).fit(
        cal, cal["occupied"].astype(int).to_numpy()
    )
    with (art_dir / "model1_baseline.pkl").open("wb") as fh:
        pickle.dump(full_model, fh)

    metrics = evaluate_occupancy_predictions(cal, oof)
    cal_out = cal[["site_id", "species_id", "wave", "region", "occupied", "naive_rep_rate"]].copy()
    cal_out["pred_prob"] = oof
    cal_out["fold"] = folds
    cal_out.to_pickle(out_dir / "oof_model1_baseline.pkl")

    meta = {
        "model_name": BaselineOccupancyModel.name,
        "metrics": metrics,
        "train_eval_seconds": round(time.perf_counter() - t0, 4),
        "cv_inference_seconds": round(inf_elapsed, 4),
        "peak_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
    }
    (out_dir / "metrics_model1_baseline.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("M1_BASELINE_DONE", f"logloss={metrics['log_loss']}", f"brier={metrics['brier_score']}", f"auc={metrics['roc_auc']}", f"trend_mae={metrics['region_wave_trend_mae']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
