"""Phase 14D — Export Verified Blind Predictions, Regional Trends & Official Submission Artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config


def validate_submission_bundle(
    pred_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    expected_blind_sites: set[str],
    cal_sites: set[str],
    budget_limit: int = 30,
    min_per_region: int = 2,
) -> dict:
    checks: dict[str, bool] = {}
    checks["exact_row_count_2400"] = len(pred_df) == 2400
    checks["no_missing_predictions"] = not pred_df[["predicted_occupancy_prob", "ci95_low", "ci95_high", "uncertainty_entropy_nats"]].isna().any().any()
    checks["no_infinite_values"] = bool(np.isfinite(pred_df["predicted_occupancy_prob"]).all() and np.isfinite(pred_df["uncertainty_entropy_nats"]).all())
    checks["probabilities_in_unit_interval"] = bool(((pred_df["predicted_occupancy_prob"] >= 0.0) & (pred_df["predicted_occupancy_prob"] <= 1.0)).all())
    checks["unique_composite_keys"] = int(pred_df.duplicated(["site_id", "species_id", "wave"]).sum()) == 0
    checks["strictly_blind_sites_only"] = set(pred_df["site_id"].unique()) == expected_blind_sites and len(set(pred_df["site_id"].unique()) & cal_sites) == 0
    checks["labelled_unevaluated_blind"] = bool((pred_df["evaluation_status"] == "UNEVALUATED_BLIND_PREDICTION").all())

    sel = audit_df[audit_df["selected"] == 1]
    reg_cnts = sel["region"].value_counts().to_dict()
    checks["audit_covers_all_60_blind_sites"] = set(audit_df["site_id"].unique()) == expected_blind_sites
    checks["audit_binary_selection"] = set(audit_df["selected"].unique()).issubset({0, 1})
    checks["audit_total_cost_within_budget_30"] = int(sel["audit_cost"].sum()) <= budget_limit
    checks["audit_min_2_sites_every_region"] = all(int(reg_cnts.get(r, 0)) >= min_per_region for r in ("CENTRAL", "NORTH", "SOUTH"))
    checks["all_passed"] = all(checks.values())
    return {
        "checks": checks,
        "blind_prediction_rows": int(len(pred_df)),
        "audit_selected_sites": int(len(sel)),
        "audit_total_cost": int(sel["audit_cost"].sum()),
        "audit_region_counts": {k: int(v) for k, v in reg_cnts.items()},
    }


def main() -> int:
    cfg = load_ghost_config()
    out_dir = PROJECT_ROOT / cfg["paths"]["outputs_dir"]
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    sub_dir = PROJECT_ROOT / cfg["paths"]["submissions_dir"]
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    sub_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_pickle(cache_dir / "site_wave_panel.pkl")
    cal_sites = set(panel[panel["partition"] == "CAL"]["site_id"].unique())
    blind_sites = set(panel[panel["partition"] == "BLIND"]["site_id"].unique())

    blind_m3 = pd.read_pickle(out_dir / "blind_predictions_detailed.pkl").sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)
    opt_df = pd.read_csv(out_dir / "blind_site_optimization_full.csv").sort_values(["selected", "utility_score"], ascending=[False, False]).reset_index(drop=True)

    # Identify genuine decline flags per site x species across W0 -> W3
    w0 = blind_m3[blind_m3["wave"] == "W0"].set_index(["site_id", "species_id"])
    w3 = blind_m3[blind_m3["wave"] == "W3"].set_index(["site_id", "species_id"])
    loss_prob_map = (w0["pred_prob"] * (1.0 - w3["pred_prob"])).to_dict()
    blind_m3["w0_to_w3_loss_prob"] = [round(float(loss_prob_map[(r.site_id, r.species_id)]), 4) for r in blind_m3.itertuples()]

    sub_pred = pd.DataFrame(
        {
            "site_id": blind_m3["site_id"],
            "region": blind_m3["region"],
            "species_id": blind_m3["species_id"],
            "wave": blind_m3["wave"],
            "predicted_occupancy_prob": blind_m3["pred_prob"].round(5),
            "predicted_occupied": (blind_m3["pred_prob"] >= 0.5).astype(int),
            "ci95_low": blind_m3["ci95_low"].round(5),
            "ci95_high": blind_m3["ci95_high"].round(5),
            "uncertainty_entropy_nats": blind_m3["entropy_nats"].round(5),
            "posterior_std": blind_m3["posterior_std"].round(5),
            "hmm_component_prob": blind_m3["hmm_prob"].round(5),
            "gbdt_component_prob": blind_m3["m2_prob"].round(5),
            "w0_to_w3_loss_prob": blind_m3["w0_to_w3_loss_prob"],
            "evaluation_status": "UNEVALUATED_BLIND_PREDICTION",
        }
    )
    sub_pred.to_csv(sub_dir / "ghost_occupancy_predictions.csv", index=False)

    # Regional trend diagnosis table across BLIND 60 sites
    reg_trends = (
        blind_m3.groupby(["region", "wave"], as_index=False)
        .agg(
            estimated_occupancy_prob=("pred_prob", "mean"),
            naive_reported_rate=("naive_rep_rate", "mean"),
            mean_effort_fraction=("mean_effort_frac", "mean"),
            firmware_f2_fraction=("f2_fraction", "mean"),
            mean_entropy_nats=("entropy_nats", "mean"),
        )
        .round(5)
    )
    reg_trends["diagnosis"] = np.where(
        reg_trends["region"] == "CENTRAL",
        "Genuine ecological decline driven by habitat loss",
        np.where(
            reg_trends["region"] == "NORTH",
            "Ghost decline artifact: severe W2-W3 sampling effort drop & outages",
            "Phantom increase artifact: W2-W3 100% Firmware F2 false-positive inflation",
        ),
    )
    reg_trends.to_csv(sub_dir / "ghost_regional_trends.csv", index=False)

    audit_sub = opt_df[
        [
            "site_id",
            "region",
            "audit_cost",
            "selected",
            "utility_score",
            "utility_per_cost",
            "expected_local_losses",
            "weighted_expected_losses",
            "mean_entropy",
            "mean_posterior_std",
            "mean_pred_occ",
            "naive_mean_det",
            "mean_outage_frac",
            "mean_f2_frac",
        ]
    ].copy()
    audit_sub.to_csv(sub_dir / "ghost_field_audit_plan.csv", index=False)

    validation = validate_submission_bundle(
        sub_pred,
        audit_sub,
        expected_blind_sites=blind_sites,
        cal_sites=cal_sites,
        budget_limit=int(cfg["optimization"]["budget_units"]),
        min_per_region=int(cfg["optimization"]["min_sites_per_region"]),
    )
    (reports_dir / "submission_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    if not validation["checks"]["all_passed"]:
        raise AssertionError(f"Submission validation failed: {validation}")

    print("SUBMISSION_EXPORTED_AND_VALIDATED", validation["audit_region_counts"], f"cost={validation['audit_total_cost']}/30")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
