"""Phase 14C/14D — Run Constrained Field-Verification Site Optimization (30 units, >= 2 sites/region)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config
from ghost_population.optimization.site_selector import (
    score_sites_for_verification,
    solve_field_audit_milp,
)


def main() -> int:
    cfg = load_ghost_config()
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    art_dir = PROJECT_ROOT / cfg["paths"]["artifacts_dir"]
    out_dir = PROJECT_ROOT / cfg["paths"]["outputs_dir"]
    opt_cfg = cfg["optimization"]

    panel = pd.read_pickle(cache_dir / "site_wave_panel.pkl")
    rep_df = pd.read_pickle(cache_dir / "replicate_features.pkl")
    with (art_dir / "model3_hybrid_hmm.pkl").open("rb") as fh:
        final_m3 = pickle.load(fh)

    blind_panel = panel[panel["partition"] == "BLIND"].copy().reset_index(drop=True)
    blind_sites = set(blind_panel["site_id"].unique())
    blind_pred = final_m3.predict_detailed(blind_panel, rep_df[rep_df["site_id"].isin(blind_sites)])
    blind_pred.to_pickle(out_dir / "blind_predictions_detailed.pkl")

    site_scores = score_sites_for_verification(
        blind_pred,
        alpha_uncertainty=float(opt_cfg["alpha_uncertainty"]),
        alpha_decline=float(opt_cfg["alpha_genuine_decline"]),
        alpha_conservation_entropy=float(opt_cfg["alpha_conservation_entropy"]),
    )
    opt_df, opt_summary = solve_field_audit_milp(
        site_scores,
        budget_units=int(opt_cfg["budget_units"]),
        min_sites_per_region=int(opt_cfg["min_sites_per_region"]),
        regions=tuple(opt_cfg["regions"]),
    )
    opt_df.to_csv(out_dir / "blind_site_optimization_full.csv", index=False)
    (out_dir / "blind_site_optimization_summary.json").write_text(json.dumps(opt_summary, indent=2), encoding="utf-8")

    # Sensitivity check across CAL OOF predictions as well
    oof_m3 = pd.read_pickle(out_dir / "oof_model3_hybrid.pkl")
    cal_scores = score_sites_for_verification(
        oof_m3,
        alpha_uncertainty=float(opt_cfg["alpha_uncertainty"]),
        alpha_decline=float(opt_cfg["alpha_genuine_decline"]),
        alpha_conservation_entropy=float(opt_cfg["alpha_conservation_entropy"]),
    )
    cal_opt_df, cal_opt_summary = solve_field_audit_milp(
        cal_scores,
        budget_units=int(opt_cfg["budget_units"]),
        min_sites_per_region=int(opt_cfg["min_sites_per_region"]),
        regions=tuple(opt_cfg["regions"]),
    )
    (out_dir / "cal_site_optimization_summary.json").write_text(json.dumps(cal_opt_summary, indent=2), encoding="utf-8")

    print("OPTIMIZER_BLIND:", opt_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
