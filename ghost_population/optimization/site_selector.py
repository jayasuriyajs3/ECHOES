"""Phase 14C/14D Constrained Field-Verification Site Optimization via Exact MILP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def score_sites_for_verification(
    pred_panel: pd.DataFrame,
    alpha_uncertainty: float = 0.45,
    alpha_decline: float = 0.35,
    alpha_conservation_entropy: float = 0.20,
) -> pd.DataFrame:
    """Aggregate species-wave posteriors to per-site ecological investigation priority utility U_s."""
    w0 = pred_panel[pred_panel["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3 = pred_panel[pred_panel["wave"] == "W3"].set_index(["site_id", "species_id"])
    p_loss = (w0["pred_prob"] * (1.0 - w3["pred_prob"])).groupby("site_id").sum()
    w_loss = (w0["pred_prob"] * (1.0 - w3["pred_prob"]) * w0["conservation_weight"]).groupby("site_id").sum()

    site_df = pred_panel.groupby(["site_id", "region", "audit_cost"], as_index=False).agg(
        mean_entropy=("entropy_nats", "mean"),
        mean_posterior_std=("posterior_std", "mean"),
        mean_pred_occ=("pred_prob", "mean"),
        naive_mean_det=("naive_rep_rate", "mean"),
        mean_outage_frac=("outage_fraction", "mean"),
        mean_f2_frac=("f2_fraction", "mean"),
        canopy_drop_w0_w3=("delta_canopy_w0", lambda s: float(-s.iloc[-1])),
        weighted_entropy=(
            "entropy_nats",
            lambda s: float(np.mean(s.to_numpy() * pred_panel.loc[s.index, "conservation_weight"].to_numpy())),
        ),
    )
    site_df["expected_local_losses"] = site_df["site_id"].map(p_loss.to_dict()).fillna(0.0)
    site_df["weighted_expected_losses"] = site_df["site_id"].map(w_loss.to_dict()).fillna(0.0)

    # Normalize components to [0, 1] across candidate pool for stable composite utility
    def _norm(v: pd.Series) -> pd.Series:
        rng = float(v.max() - v.min())
        return (v - v.min()) / rng if rng > 1e-9 else pd.Series(0.0, index=v.index)

    u_unc = _norm(site_df["mean_entropy"] + 2.0 * site_df["mean_posterior_std"])
    u_dec = _norm(site_df["weighted_expected_losses"] + 0.5 * np.maximum(site_df["canopy_drop_w0_w3"], 0.0))
    u_cons = _norm(site_df["weighted_entropy"])

    site_df["utility_score"] = (
        alpha_uncertainty * u_unc + alpha_decline * u_dec + alpha_conservation_entropy * u_cons
    ).round(6)
    site_df["utility_per_cost"] = (site_df["utility_score"] / np.maximum(site_df["audit_cost"], 1.0)).round(6)
    return site_df.sort_values("site_id").reset_index(drop=True)


def solve_field_audit_milp(
    site_scores: pd.DataFrame,
    budget_units: int = 30,
    min_sites_per_region: int = 2,
    regions: tuple[str, ...] = ("CENTRAL", "NORTH", "SOUTH"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Solve exact 0-1 integer knapsack + regional floor constraints:
        max sum(u_s * x_s)
        s.t. sum(cost_s * x_s) <= budget_units
             sum_{s in R} x_s >= min_sites_per_region for all R
             x_s in {0, 1}
    """
    n = len(site_scores)
    costs = site_scores["audit_cost"].to_numpy(dtype=float)
    utilities = site_scores["utility_score"].to_numpy(dtype=float)

    # Objective: minimize -utilities
    c_obj = -utilities
    rows_A = [costs]
    lb = [-np.inf]
    ub = [float(budget_units)]

    for r in regions:
        mask = (site_scores["region"] == r).to_numpy(dtype=float)
        rows_A.append(mask)
        lb.append(float(min_sites_per_region))
        ub.append(float(n))

    A = np.vstack(rows_A)
    constraints = LinearConstraint(A, lb, ub)
    integrality = np.ones(n, dtype=int)
    bounds = Bounds(0, 1)

    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)
    if not res.success:
        raise RuntimeError(f"MILP failed to find optimal field-audit allocation: {res.message}")

    chosen = np.rint(res.x).astype(int)
    out = site_scores.copy()
    out["selected"] = chosen
    sel_df = out[out["selected"] == 1].sort_values(["region", "utility_score"], ascending=[True, False]).reset_index(drop=True)

    region_counts = {r: int((sel_df["region"] == r).sum()) for r in regions}
    region_costs = {r: int(sel_df[sel_df["region"] == r]["audit_cost"].sum()) for r in regions}
    total_cost = int(sel_df["audit_cost"].sum())

    summary = {
        "solver_status": "OPTIMAL",
        "budget_limit": int(budget_units),
        "total_cost_used": total_cost,
        "budget_remaining": int(budget_units - total_cost),
        "selected_sites_count": int(len(sel_df)),
        "min_sites_per_region_required": int(min_sites_per_region),
        "region_counts": region_counts,
        "region_costs": region_costs,
        "constraints_satisfied": bool(
            total_cost <= budget_units and all(v >= min_sites_per_region for v in region_counts.values())
        ),
        "total_utility": round(float(sel_df["utility_score"].sum()), 5),
        "selected_site_ids": sel_df["site_id"].tolist(),
    }
    return out, summary
