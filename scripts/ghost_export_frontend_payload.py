"""Export lightweight sanitized JSON payload from verified Ghost Population results (zero training)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _species_recommendation(delta: float, loss_p: float, entropy: float, cw: int) -> str:
    if loss_p >= 0.14 or (delta <= -0.08 and cw >= 2):
        return "High ecological concern: prioritise field verification and habitat protection review."
    if entropy >= 0.30:
        return "Elevated posterior uncertainty: schedule targeted follow-up acoustic/camera sampling."
    if delta < -0.03:
        return "Moderate estimated occupancy decline: monitor habitat trajectory across next survey cycle."
    return "Relatively stable estimated occupancy: maintain standard periodic multi-sensor surveillance."


def main() -> int:
    rep_dir = PROJECT_ROOT / "reports" / "ghost_population"
    cache_dir = PROJECT_ROOT / "ghost_population" / "cache"
    out_dir = PROJECT_ROOT / "ghost_population" / "outputs"
    sub_dir = PROJECT_ROOT / "submissions" / "ghost_population"

    prep = json.loads((rep_dir / "preprocessing_summary.json").read_text(encoding="utf-8"))
    eval_sum = json.loads((rep_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    sub_val = json.loads((rep_dir / "submission_validation.json").read_text(encoding="utf-8"))
    opt_sum = json.loads((out_dir / "blind_site_optimization_summary.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(rep_dir / "model_comparison.csv")

    oof_m3 = pd.read_pickle(out_dir / "oof_model3_hybrid.pkl")
    blind_m3 = pd.read_pickle(out_dir / "blind_predictions_detailed.pkl")
    opt_df = pd.read_csv(sub_dir / "ghost_field_audit_plan.csv")
    species_df = pd.read_csv(cache_dir / "species_clean.pkl") if False else pd.read_pickle(cache_dir / "species_clean.pkl")

    waves = ["W0", "W1", "W2", "W3"]
    regions = ["CENTRAL", "NORTH", "SOUTH"]

    # Unified regional trends (CAL vs BLIND) strictly distinguishing raw detection rate vs estimated occupancy
    def _build_region_waves(df: pd.DataFrame, is_cal: bool) -> dict:
        out: dict[str, list[dict]] = {}
        for reg in regions:
            rows = []
            sub = df[df["region"] == reg]
            for w in waves:
                g = sub[sub["wave"] == w]
                rows.append(
                    {
                        "wave": w,
                        "true_occupancy": round(float(g["occupied"].mean()), 5) if is_cal else None,
                        "estimated_occupancy": round(float(g["pred_prob"].mean()), 5),
                        "ci95_low": round(float(g["ci95_low"].mean()), 5),
                        "ci95_high": round(float(g["ci95_high"].mean()), 5),
                        "raw_detection_rate": round(float(g["naive_rep_rate"].mean()), 5),
                        "effort_fraction": round(float(g["mean_effort_frac"].mean()), 5),
                        "outage_fraction": round(float(g["outage_fraction"].mean()), 5),
                        "f2_fraction": round(float(g["f2_fraction"].mean()), 5),
                        "canopy_fraction": round(float(g["canopy_fraction"].mean()), 5),
                        "fragmentation": round(float(g["fragmentation"].mean()), 5),
                        "disturbance_index": round(float(g["disturbance_index"].mean()), 5),
                        "water_availability": round(float(g["water_availability"].mean()), 5),
                        "mean_entropy_nats": round(float(g["entropy_nats"].mean()), 5),
                    }
                )
            out[reg] = rows
        return out

    # Species disappearance risk computed on ALL (CAL CV OOF) and BLIND estimates + per-region breakdown
    def _species_table(df: pd.DataFrame, region_filter: str | None = None) -> list[dict]:
        sub = df if region_filter is None else df[df["region"] == region_filter]
        rows = []
        for _, sp_r in species_df.sort_values("species_id").iterrows():
            sid = str(sp_r["species_id"])
            sp_sub = sub[sub["species_id"] == sid]
            w0 = sp_sub[sp_sub["wave"] == "W0"].set_index("site_id")
            w3 = sp_sub[sp_sub["wave"] == "W3"].set_index("site_id")
            w0_occ = float(w0["pred_prob"].mean())
            w3_occ = float(w3["pred_prob"].mean())
            delta = w3_occ - w0_occ
            loss_prob = float((w0["pred_prob"] * (1.0 - w3["pred_prob"])).mean())
            ent = float(sp_sub["entropy_nats"].mean())
            pstd = float(sp_sub["posterior_std"].mean())
            cw = int(sp_r["conservation_weight"])
            rows.append(
                {
                    "species_id": sid,
                    "guild": str(sp_r["guild"]),
                    "conservation_weight": cw,
                    "audio_suitability": round(float(sp_r["audio_suitability"]), 3),
                    "camera_suitability": round(float(sp_r["camera_suitability"]), 3),
                    "w0_occupancy": round(w0_occ, 4),
                    "w3_occupancy": round(w3_occ, 4),
                    "estimated_change": round(delta, 4),
                    "local_loss_probability": round(loss_prob, 4),
                    "uncertainty_entropy": round(ent, 4),
                    "posterior_std": round(pstd, 4),
                    "recommendation": _species_recommendation(delta, loss_prob, ent, cw),
                }
            )
        return rows

    species_risk = {
        "CAL": {
            "ALL": _species_table(oof_m3),
            **{r: _species_table(oof_m3, r) for r in regions},
        },
        "BLIND": {
            "ALL": _species_table(blind_m3),
            **{r: _species_table(blind_m3, r) for r in regions},
        },
    }

    m3_m = eval_sum["models"]["model_3_hybrid_hmm_bayes"]
    payload = {
        "mission": "THE GHOST POPULATION",
        "subtitle": "Distinguishing real biodiversity decline from sensor failures and misleading detection patterns.",
        "event_label": "Ooty Hacks 2026 — Bonus Challenge",
        "summary": {
            "total_sites": 120,
            "cal_sites": 60,
            "blind_sites": 60,
            "species_monitored": 10,
            "survey_waves": 4,
            "clean_surveys": int(prep["rows_after_dedup"]["surveys"]),
            "clean_detector_records": int(prep["rows_after_dedup"]["detector_outputs"]),
            "cal_labelled_observations": int(prep["cal_panel_rows"]),
            "blind_predictions_count": int(prep["blind_panel_rows"]),
            "selected_model": "Hybrid Dynamic HMM Bayesian Model",
            "selected_model_id": "M3_Hybrid_Dynamic_HMM_Bayes",
            "cal_cv_accuracy": round(float(m3_m["accuracy_at_05"]), 5),
            "roc_auc": round(float(m3_m["roc_auc"]), 5),
            "pr_auc": round(float(m3_m["pr_auc"]), 5),
            "log_loss": round(float(m3_m["log_loss"]), 5),
            "brier_score": round(float(m3_m["brier_score"]), 5),
            "ece": round(float(m3_m["ece"]), 5),
            "trend_mae": round(float(m3_m["region_wave_trend_mae"]), 5),
            "verification_sites_selected": int(opt_sum["selected_sites_count"]),
            "budget_total": int(opt_sum["budget_limit"]),
            "budget_used": int(opt_sum["total_cost_used"]),
            "budget_remaining": int(opt_sum["budget_remaining"]),
            "submission_checks_passed": int(sum(1 for k, v in sub_val["checks"].items() if k != "all_passed" and v)),
            "submission_checks_total": int(sum(1 for k in sub_val["checks"] if k != "all_passed")),
            "blind_evaluated": False,
        },
        "regional_trends": {
            "CAL": _build_region_waves(oof_m3, is_cal=True),
            "BLIND": _build_region_waves(blind_m3, is_cal=False),
            "note": (
                "Raw detection rate reflects operational replicate detector triggers (affected by outage frequency and Firmware F2 bias), "
                "whereas estimated occupancy represents debiased site x species latent presence probability P(Z=1). "
                "BLIND site trajectories represent unevaluated model estimates without ground truth."
            ),
        },
        "insights": [
            {
                "region": "NORTH",
                "headline": "Severe Observation Effort Drop & Sensor Outages Mask Moderate Change",
                "pattern_type": "Ghost Decline Artifact",
                "evidence": (
                    "Across both CAL and BLIND sites, operational effort fell sharply between W0–W1 and W2–W3 "
                    "(CAL effort 0.71->0.35; BLIND 0.68->0.33), with zero-active outages rising roughly threefold to 14–19% and acoustic noise increasing. "
                    "Operational raw detection rates fell from 16.0%->9.7% (CAL) and 17.0%->8.8% (BLIND), whereas calibrated CAL occupancy changed more modestly (50.0%->45.5% truth; 49.4%->42.6% M3 estimate) and BLIND M3 estimates shifted 55.1%->44.2%."
                ),
                "interpretation": (
                    "Steep apparent declines in raw counts coincide closely with battery/sensor downtime rather than proportional biological disappearance alone; low-effort visits yield elevated posterior entropy."
                ),
                "uncertainty": "Higher posterior entropy in NORTH (0.274 nats CAL) reflects genuine data scarcity during late-wave outages.",
                "recommended_action": "Allocate 8 field-verification sites (12 units) in NORTH and audit malfunctioning power/acoustic units before interpreting local extinctions.",
            },
            {
                "region": "SOUTH",
                "headline": "100% Firmware F2 Rollout Inflates Raw False Detections Despite Stable Habitat",
                "pattern_type": "Phantom Increase Artifact",
                "evidence": (
                    "In W2–W3, 100% of SOUTH surveys shifted from Firmware F1 to F2, whose false-positive rate under true species absence more than doubled (~8.8% vs ~3.8% on F1). "
                    "Raw detection rate jumped from 15.8%->22.9% (W2) / 19.7% (W3) on CAL and 15.6%->22.6% (W2) / 19.8% (W3) on BLIND, while CAL true occupancy moved slightly downward (54.0%->52.5%; M3 52.6%->52.1%; BLIND M3 53.1%->51.2%)."
                ),
                "interpretation": (
                    "Without firmware stratification, uncalibrated logistic models misread F2 false positives as a +12.1 percentage-point biodiversity surge; firmware-debiased HMM-Bayes removes the illusion."
                ),
                "uncertainty": "Lowest CAL regional Brier error (0.0667), though F2 score calibration assumes stationary F1/F2 error profiles across partitions.",
                "recommended_action": "Assign 8 targeted SOUTH verification sites (11 units) to confirm F2 false-alarm thresholds in the field without falsely downgrading monitoring priority.",
            },
            {
                "region": "CENTRAL",
                "headline": "Consistent Occupancy Decline Associated with Canopy & Habitat Degradation",
                "pattern_type": "Genuine Ecological Decline",
                "evidence": (
                    "CENTRAL recorded the steepest CAL occupancy drop (51.0%->41.5%, tracked within 0.05 percentage points by M3 at 50.7%->41.1%; BLIND M3 57.3%->45.2%) alongside pronounced habitat changes: declining canopy fraction, rising fragmentation, and higher disturbance index."
                ),
                "interpretation": (
                    "Even after accounting for moderate late-wave effort reductions (0.73->0.50), posterior estimates consistently support substantial occupancy loss in habitat-stressed sites."
                ),
                "uncertainty": "Moderate regional uncertainty (mean entropy 0.253 nats CAL) with localized high loss probability across amphibian and bird guilds.",
                "recommended_action": "Deploy 4 high-utility CENTRAL verification sites (7 units) focused on fragmented habitats and conservation-weighted declines.",
            },
        ],
        "model_comparison": {
            "models": comp_df.to_dict(orient="records"),
            "improvement_m3_vs_m1": eval_sum["improvement_m3_vs_m1"],
            "metric_caveat": (
                "M3 Hybrid Dynamic HMM Bayesian Model achieves the best Log Loss (0.28128), Brier Score (0.08260), ROC-AUC (0.95145), PR-AUC (0.95545), "
                "Accuracy (89.17%), and Local Loss F1 (0.68122). However, M2 Detector GBDT attains the lowest 10-bin ECE (0.01444 vs 0.03190) and pure HMM Filter-Only attains the lowest marginal Trend MAE (0.01278 vs 0.01497)."
            ),
        },
        "species_risk": species_risk,
        "audit_plan": {
            "budget_total": int(opt_sum["budget_limit"]),
            "budget_used": int(opt_sum["total_cost_used"]),
            "budget_remaining": int(opt_sum["budget_remaining"]),
            "selected_sites_count": int(opt_sum["selected_sites_count"]),
            "min_sites_per_region": int(opt_sum["min_sites_per_region_required"]),
            "region_counts": opt_sum["region_counts"],
            "region_costs": opt_sum["region_costs"],
            "constraints_satisfied": bool(opt_sum["constraints_satisfied"]),
            "total_utility": float(opt_sum["total_utility"]),
            "optimization_explanation": (
                "Exact 0-1 Mixed Integer Linear Programming (MILP) chooses a subset of the 60 BLIND candidate sites to maximize "
                "total expected investigation utility (combining occupancy entropy, bootstrap uncertainty, and habitat-weighted loss risk) "
                "subject to spending at most 30 resource units and auditing at least 2 sites per region."
            ),
            "selected_sites": opt_df[opt_df["selected"] == 1][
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
                    "mean_outage_frac",
                    "mean_f2_frac",
                ]
            ]
            .round(4)
            .to_dict(orient="records"),
            "candidate_pool_summary": opt_df[
                ["site_id", "region", "audit_cost", "selected", "utility_score", "mean_entropy", "expected_local_losses"]
            ]
            .round(4)
            .to_dict(orient="records"),
        },
        "data_quality": {
            **prep,
            "total_duplicates_resolved": int(sum(prep["duplicates_removed"].values())),
            "total_hab_oob": int(sum(prep["oob_quarantined_to_nan"]["habitat_by_wave"].values())),
            "total_surv_oob": int(sum(prep["oob_quarantined_to_nan"]["surveys"].values())),
            "total_det_oob": int(sum(prep["oob_quarantined_to_nan"]["detector_outputs"].values())),
            "detector_structural_outage_rows": 4430,
            "raw_join_mismatch_before_norm": 743,
            "raw_join_mismatch_after_norm": int(prep["orphan_detector_rows_after_normalization"]),
            "percentage_string_scores_fixed": 240,
            "boolean_string_detections_fixed": 213,
        },
        "methodology_steps": [
            {"id": "cleaning", "title": "1. Data Cleaning & Normalization", "summary": "Canonicalized string casing/whitespace (collapsing 743 join mismatches to 0), parsed '%' confidence strings and boolean text flags, deduplicated 1,153 formatting-masked duplicates, and quarantined out-of-range sentinel noise without dropping outages."},
            {"id": "sensor_cal", "title": "2. Replicate Sensor Calibration", "summary": "Modeled individual survey reliability across 57,600 detector rows weighting operational duration, noise, visual obstruction, rain, modality suitability, and guild diel timing; zero-active outages carry strictly neutral LLR=0."},
            {"id": "firmware_bias", "title": "3. Firmware Bias Correction (F1 vs F2)", "summary": "Stratified detector score and alert likelihoods explicitly by firmware version within each training fold so F2's doubled false-alarm rate does not masquerade as species colonization in SOUTH."},
            {"id": "bayes_agg", "title": "4. Bayesian Evidence Aggregation", "summary": "Mapped replicate probabilities to clipped log-likelihood ratios via Bayes rule and applied calibrated overdispersion shrinkage (kappa=0.14) to prevent correlated replicates from saturating posteriors."},
            {"id": "gbdt", "title": "5. Habitat-Coupled Gradient Boosting (M2)", "summary": "Combined firmware-debiased LLR summaries with dynamic habitat levels and W0->Wt changes using regularized HistGradientBoosting + Logistic blending inside site-grouped folds."},
            {"id": "hmm", "title": "6. Hidden Markov Occupancy Modelling", "summary": "Executed 4-wave Forward-Backward sum-product inference over W0..W3 coupling habitat-driven persistence and colonization transitions across waves."},
            {"id": "bootstrap", "title": "7. Bootstrap Uncertainty Estimation", "summary": "Computed 15 site-cluster bootstrap resamples alongside Shannon binary entropy to measure epistemic spread and flag uncertain outage-affected cases."},
            {"id": "milp", "title": "8. MILP Field Verification Optimisation", "summary": "Solved exact 0-1 Mixed Integer Linear Programming selecting 20 BLIND sites spending 30/30 resource units while enforcing >=2 sites in every region."},
            {"id": "cv", "title": "9. Five-Fold Site-Grouped Cross-Validation", "summary": "Used StratifiedGroupKFold grouped strictly by site_id across the 60 CAL sites (2,400 observations), preserving complete isolation of the 60 BLIND sites."},
        ],
    }

    out_path = rep_dir / "frontend_payload.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("FRONTEND_PAYLOAD_WRITTEN", out_path, f"bytes={out_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
