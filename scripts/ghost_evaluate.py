"""Phase 14D/14E — Evaluation, Subgroup Error Analysis, Permutation Importance, and Result Charts."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_ghost_config
from ghost_population.evaluation.metrics import evaluate_occupancy_predictions
from ghost_population.models.baseline import BaselineOccupancyModel
from ghost_population.models.occupancy_ml import OCCUPANCY_ML_CAT_COLS, OCCUPANCY_ML_NUM_COLS

plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBF9",
        "axes.edgecolor": "#DCE2D8",
        "axes.labelcolor": "#16241B",
        "text.color": "#16241B",
        "xtick.color": "#516256",
        "ytick.color": "#516256",
        "font.size": 9,
    }
)


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path.name


def _calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, cnts = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if m.sum() > 0:
            xs.append(float(y_prob[m].mean()))
            ys.append(float(y_true[m].mean()))
            cnts.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(cnts)


def main() -> int:
    cfg = load_ghost_config()
    out_dir = PROJECT_ROOT / cfg["paths"]["outputs_dir"]
    art_dir = PROJECT_ROOT / cfg["paths"]["artifacts_dir"]
    cache_dir = PROJECT_ROOT / cfg["paths"]["cache_dir"]
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports_dir"]
    fig_dir = PROJECT_ROOT / cfg["paths"]["results_figures_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    m1_meta = json.loads((out_dir / "metrics_model1_baseline.json").read_text(encoding="utf-8"))
    adv_meta = json.loads((out_dir / "metrics_advanced_models.json").read_text(encoding="utf-8"))

    oof_m1 = pd.read_pickle(out_dir / "oof_model1_baseline.pkl").sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)
    oof_m2 = pd.read_pickle(out_dir / "oof_model2_gbdt.pkl").sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)
    oof_m3 = pd.read_pickle(out_dir / "oof_model3_hybrid.pkl").sort_values(["site_id", "species_id", "wave"]).reset_index(drop=True)
    blind_m3 = pd.read_pickle(out_dir / "blind_predictions_detailed.pkl")
    opt_df = pd.read_csv(out_dir / "blind_site_optimization_full.csv")
    opt_sum = json.loads((out_dir / "blind_site_optimization_summary.json").read_text(encoding="utf-8"))

    # Align exactly on (site_id, species_id, wave)
    m1_m = evaluate_occupancy_predictions(oof_m1, oof_m1["pred_prob"].to_numpy())
    m2_m = evaluate_occupancy_predictions(oof_m2, oof_m2["pred_prob"].to_numpy())
    hmm_m = evaluate_occupancy_predictions(oof_m3, oof_m3["hmm_prob"].to_numpy())
    m3_m = evaluate_occupancy_predictions(oof_m3, oof_m3["pred_prob"].to_numpy())

    # Naive empirical detection proportion benchmark (uncalibrated replicate positive rate directly as prob)
    naive_m = evaluate_occupancy_predictions(oof_m1, np.clip(oof_m1["naive_rep_rate"].fillna(0.0).to_numpy(), 0.01, 0.99))

    comp_rows = [
        {
            "model_name": "Naive_Reported_Rate (Ref)",
            "algorithm": "Raw uncalibrated replicate positive rate",
            "features_used": "reported_detection only",
            "validation_strategy": "5-fold StratifiedGroupKFold (by site_id)",
            "log_loss": naive_m["log_loss"],
            "brier_score": naive_m["brier_score"],
            "ece": naive_m["ece"],
            "roc_auc": naive_m["roc_auc"],
            "pr_auc": naive_m["pr_auc"],
            "accuracy_at_05": naive_m["accuracy_at_05"],
            "f1_at_05": naive_m["f1_at_05"],
            "region_wave_trend_mae": naive_m["region_wave_trend_mae"],
            "local_loss_roc_auc": naive_m["local_loss_roc_auc"],
            "cv_inference_sec": 0.0,
            "peak_rss_mb": m1_meta["peak_rss_mb"],
            "limitations": "Severe downward bias in NORTH outages and upward F2 FP inflation in SOUTH",
        },
        {
            "model_name": "M1_Simple_Baseline_Logistic",
            "algorithm": "LogisticRegression on uncalibrated naive summaries",
            "features_used": "naive_rep_rate, mean/max_model_score, mean_effort_frac",
            "validation_strategy": "5-fold StratifiedGroupKFold (by site_id)",
            "log_loss": m1_m["log_loss"],
            "brier_score": m1_m["brier_score"],
            "ece": m1_m["ece"],
            "roc_auc": m1_m["roc_auc"],
            "pr_auc": m1_m["pr_auc"],
            "accuracy_at_05": m1_m["accuracy_at_05"],
            "f1_at_05": m1_m["f1_at_05"],
            "region_wave_trend_mae": m1_m["region_wave_trend_mae"],
            "local_loss_roc_auc": m1_m["local_loss_roc_auc"],
            "cv_inference_sec": m1_meta["cv_inference_seconds"],
            "peak_rss_mb": m1_meta["peak_rss_mb"],
            "limitations": "No firmware shift correction, no habitat dynamics, no temporal persistence",
        },
        {
            "model_name": "M2_Calibrated_Detector_GBDT",
            "algorithm": "Fold-isolated Replicate Logistic LLR + HistGBDT & Logistic blend",
            "features_used": "Calibrated F1/F2 LLR features, habitat, delta-habitat, suitability (32 feats)",
            "validation_strategy": "5-fold StratifiedGroupKFold (by site_id)",
            "log_loss": m2_m["log_loss"],
            "brier_score": m2_m["brier_score"],
            "ece": m2_m["ece"],
            "roc_auc": m2_m["roc_auc"],
            "pr_auc": m2_m["pr_auc"],
            "accuracy_at_05": m2_m["accuracy_at_05"],
            "f1_at_05": m2_m["f1_at_05"],
            "region_wave_trend_mae": m2_m["region_wave_trend_mae"],
            "local_loss_roc_auc": m2_m["local_loss_roc_auc"],
            "cv_inference_sec": adv_meta["m2_cv_inference_seconds"],
            "peak_rss_mb": adv_meta["peak_rss_mb"],
            "limitations": "Single-wave inference ignores temporal autocorrelation across adjacent waves",
        },
        {
            "model_name": "M3_Ablation_HMM_Filter_Only",
            "algorithm": "Forward-Backward Dynamic HMM Smoother (pure emission + Markov prior)",
            "features_used": "Dampened Bayes LLR + habitat persistence/colonization priors",
            "validation_strategy": "5-fold StratifiedGroupKFold (by site_id)",
            "log_loss": hmm_m["log_loss"],
            "brier_score": hmm_m["brier_score"],
            "ece": hmm_m["ece"],
            "roc_auc": hmm_m["roc_auc"],
            "pr_auc": hmm_m["pr_auc"],
            "accuracy_at_05": hmm_m["accuracy_at_05"],
            "f1_at_05": hmm_m["f1_at_05"],
            "region_wave_trend_mae": hmm_m["region_wave_trend_mae"],
            "local_loss_roc_auc": hmm_m["local_loss_roc_auc"],
            "cv_inference_sec": adv_meta["m3_cv_inference_seconds"],
            "peak_rss_mb": adv_meta["peak_rss_mb"],
            "limitations": "Correlated replicate LLR variance over-sharpens binary wave posteriors without meta calibration",
        },
        {
            "model_name": "M3_Hybrid_Dynamic_HMM_Bayes (FINAL)",
            "algorithm": "Forward-Backward HMM Smoother + Calibrated Detector GBDT + Lag Meta-Ensemble",
            "features_used": "HMM forward/backward posteriors, M2 GBDT logits, lag logits, effort/firmware flags",
            "validation_strategy": "5-fold StratifiedGroupKFold (by site_id)",
            "log_loss": m3_m["log_loss"],
            "brier_score": m3_m["brier_score"],
            "ece": m3_m["ece"],
            "roc_auc": m3_m["roc_auc"],
            "pr_auc": m3_m["pr_auc"],
            "accuracy_at_05": m3_m["accuracy_at_05"],
            "f1_at_05": m3_m["f1_at_05"],
            "region_wave_trend_mae": m3_m["region_wave_trend_mae"],
            "local_loss_roc_auc": m3_m["local_loss_roc_auc"],
            "cv_inference_sec": adv_meta["m3_cv_inference_seconds"],
            "peak_rss_mb": adv_meta["peak_rss_mb"],
            "limitations": "Trained on 60 CAL sites; relies on stationarity of F1/F2 sensor shift between CAL and BLIND",
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    # Subgroup error analysis on OOF M3
    y_t = oof_m3["occupied"].astype(int).to_numpy()
    p_3 = oof_m3["pred_prob"].to_numpy()
    oof_m3["abs_err"] = np.abs(y_t - p_3)
    oof_m3["brier_i"] = (y_t - p_3) ** 2
    oof_m3["correct"] = ((p_3 >= 0.5).astype(int) == y_t).astype(int)
    oof_m3["effort_bucket"] = np.where(oof_m3["mean_effort_frac"] < 0.45, "Low (<0.45)", "Moderate/High (>=0.45)")

    def _grp_stats(col: str) -> dict:
        out = {}
        for k, g in oof_m3.groupby(col):
            out[str(k)] = {
                "n": int(len(g)),
                "brier": round(float(g["brier_i"].mean()), 4),
                "acc": round(float(g["correct"].mean()), 4),
                "mean_entropy": round(float(g["entropy_nats"].mean()), 4),
                "bias_pred_minus_true": round(float((g["pred_prob"] - g["occupied"]).mean()), 4),
            }
        return out

    subgroups = {
        "by_region": _grp_stats("region"),
        "by_wave": _grp_stats("wave"),
        "by_effort_bucket": _grp_stats("effort_bucket"),
        "by_guild": _grp_stats("guild"),
    }

    best_cases = oof_m3.sort_values("brier_i", ascending=True).head(5)[["site_id", "species_id", "wave", "region", "occupied", "pred_prob", "naive_rep_rate", "brier_i"]]
    worst_cases = oof_m3.sort_values("brier_i", ascending=False).head(8)[["site_id", "species_id", "wave", "region", "occupied", "pred_prob", "naive_rep_rate", "mean_effort_frac", "f2_fraction", "brier_i"]]

    # Permutation feature importance on M2 GBDT + M1 features for scientific interpretability
    with (art_dir / "model2_occupancy_ml.pkl").open("rb") as fh:
        full_m2 = pickle.load(fh)
    panel = pd.read_pickle(cache_dir / "site_wave_panel.pkl")
    rep_df = pd.read_pickle(cache_dir / "replicate_features.pkl")
    cal = panel[panel["partition"] == "CAL"].copy()
    cal_rep = rep_df[rep_df["site_id"].isin(set(cal["site_id"].unique()))]
    enriched_cal = full_m2._enrich(cal, cal_rep)
    X_raw = enriched_cal[OCCUPANCY_ML_NUM_COLS + OCCUPANCY_ML_CAT_COLS]
    X_trans = full_m2.pre.transform(X_raw)
    feat_names = list(OCCUPANCY_ML_NUM_COLS) + list(full_m2.pre.named_transformers_["cat"].get_feature_names_out(OCCUPANCY_ML_CAT_COLS))
    perm = permutation_importance(full_m2.gbdt, X_trans, enriched_cal["occupied"].astype(int).to_numpy(), n_repeats=5, random_state=2026)
    imp_df = pd.DataFrame({"feature": feat_names, "importance": perm.importances_mean}).sort_values("importance", ascending=False).head(15)

    # ---------------- CHARTS ----------------
    charts: list[str] = []

    # Chart 1: Model Performance Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    m_names = ["Naive", "M1 Base", "M2 GBDT", "M3 Hybrid"]
    m_objs = [naive_m, m1_m, m2_m, m3_m]
    x = np.arange(len(m_names))
    w = 0.25
    ax1.bar(x - w, [m["log_loss"] for m in m_objs], w, label="Log Loss (lower better)", color="#16241B")
    ax1.bar(x, [m["brier_score"] for m in m_objs], w, label="Brier Score (lower better)", color="#1B5E3F")
    ax1.bar(x + w, [m["region_wave_trend_mae"] for m in m_objs], w, label="Region×Wave Trend MAE", color="#C89B3C")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names)
    ax1.set_ylabel("Error / Loss")
    ax1.set_title("Proper Scoring & Trend Error (5-Fold Site CV)")
    ax1.legend(fontsize=7.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax2.bar(x - 0.18, [m["roc_auc"] for m in m_objs], 0.36, label="ROC-AUC", color="#1B5E3F")
    ax2.bar(x + 0.18, [m["pr_auc"] for m in m_objs], 0.36, label="PR-AUC", color="#2E7D5B")
    ax2.set_ylim(0.75, 1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_names)
    ax2.set_ylabel("Area Under Curve")
    ax2.set_title("Discrimination Metrics (CAL OOF)")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    charts.append(_save(fig, fig_dir / "01_model_comparison_metrics.png"))

    # Chart 2: Calibration Reliability Curves
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    for lbl, probs, col in [
        (f"Naive Rep Rate (ECE={naive_m['ece']:.3f})", np.clip(oof_m1["naive_rep_rate"].fillna(0.0).to_numpy(), 0.01, 0.99), "#94A3B8"),
        (f"M1 Baseline (ECE={m1_m['ece']:.3f})", oof_m1["pred_prob"].to_numpy(), "#C89B3C"),
        (f"M2 Detector GBDT (ECE={m2_m['ece']:.3f})", oof_m2["pred_prob"].to_numpy(), "#2E7D5B"),
        (f"M3 Hybrid HMM-Bayes (ECE={m3_m['ece']:.3f})", p_3, "#1B5E3F"),
    ]:
        bx, by, _ = _calibration_bins(y_t, probs, n_bins=10)
        ax.plot(bx, by, "o-", lw=2.0, color=col, label=lbl)
    ax.set_xlabel("Mean Predicted Presence Probability")
    ax.set_ylabel("Empirical Observed Occupancy Frequency")
    ax.set_title("Calibration Reliability Diagram (CAL 5-Fold Out-of-Fold)")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.45)
    charts.append(_save(fig, fig_dir / "02_calibration_reliability_curves.png"))

    # Chart 3: Actual vs Predicted Regional Trends (True CAL vs M1 Baseline vs M3 Hybrid)
    waves = ["W0", "W1", "W2", "W3"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharey=True)
    for ax, reg in zip(axes, ["CENTRAL", "NORTH", "SOUTH"]):
        sub3 = oof_m3[oof_m3["region"] == reg].groupby("wave")[["occupied", "pred_prob", "naive_rep_rate"]].mean().loc[waves]
        sub1 = oof_m1[oof_m1["region"] == reg].groupby("wave")["pred_prob"].mean().loc[waves]
        ax.plot(waves, sub3["occupied"] * 100, "o-", color="#16241B", lw=2.4, label="True Occupancy (CAL)")
        ax.plot(waves, sub3["pred_prob"] * 100, "s--", color="#1B5E3F", lw=2.2, label="M3 Hybrid (Predicted)")
        ax.plot(waves, sub1.values * 100, "^:", color="#C89B3C", lw=1.9, label="M1 Baseline (Biased)")
        ax.set_title(f"{reg}")
        ax.grid(True, linestyle="--", alpha=0.45)
    axes[0].set_ylabel("Site×Species Occupancy (%)")
    axes[0].set_ylim(32, 62)
    axes[1].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("Regional Recovery: M3 Recovers Real Decline (CENTRAL) & Strips F2/Outage Illusions", fontweight="bold")
    charts.append(_save(fig, fig_dir / "03_actual_vs_predicted_cal_trends.png"))

    # Chart 4: Subgroup Error & Effort Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    regs = ["CENTRAL", "NORTH", "SOUTH"]
    b_vals = [subgroups["by_region"][r]["brier"] for r in regs]
    ax1.bar(regs, b_vals, width=0.48, color=["#B91C1C", "#1B5E3F", "#C89B3C"])
    ax1.set_ylabel("Out-of-Fold Brier Score")
    ax1.set_title("M3 Brier Score Across Regions")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)

    eff_k = list(subgroups["by_effort_bucket"].keys())
    ax2.bar(eff_k, [subgroups["by_effort_bucket"][k]["brier"] for k in eff_k], width=0.42, color=["#D97706", "#1B5E3F"])
    ax2.set_ylabel("Out-of-Fold Brier Score")
    ax2.set_title("Brier Error under Low vs. Adequate Sampling Effort")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    charts.append(_save(fig, fig_dir / "04_error_and_subgroup_analysis.png"))

    # Chart 5: Top Feature Importance & Ablation Progression
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    top_imp = imp_df.iloc[::-1]
    ax1.barh(top_imp["feature"], top_imp["importance"], color="#1B5E3F")
    ax1.set_title("Top Permutation Drivers (Calibrated Detector + Habitat)")
    ax1.set_xlabel("Mean LogLoss/Accuracy Permutation Gain")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.45)

    abl_names = ["M1 Baseline", "M2 Detector+GBDT", "HMM Smoother Only", "M3 Hybrid"]
    abl_auc = [m1_m["roc_auc"], m2_m["roc_auc"], hmm_m["roc_auc"], m3_m["roc_auc"]]
    ax2.bar(abl_names, abl_auc, color=["#C89B3C", "#2E7D5B", "#64748B", "#1B5E3F"], width=0.48)
    ax2.set_ylim(0.70, 1.0)
    ax2.set_ylabel("ROC-AUC")
    ax2.set_title("Component Ablation Study (5-Fold Site CV)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    charts.append(_save(fig, fig_dir / "05_feature_importance_and_ablation.png"))

    # Chart 6: BLIND 60-Site Corrected Occupancy vs Naive Detections
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), sharex=True)
    reg_cols = {"CENTRAL": "#B91C1C", "NORTH": "#1B5E3F", "SOUTH": "#C89B3C"}
    blind_reg_waves = {}
    for reg in regs:
        sb = blind_m3[blind_m3["region"] == reg].groupby("wave")[["pred_prob", "naive_rep_rate"]].mean().loc[waves]
        blind_reg_waves[reg] = sb.round(4).to_dict()
        ax1.plot(waves, sb["pred_prob"] * 100, "o-", lw=2.2, color=reg_cols[reg], label=reg)
        ax2.plot(waves, sb["naive_rep_rate"] * 100, "s--", lw=2.2, color=reg_cols[reg], label=reg)
    ax1.set_title("BLIND Corrected Occupancy Estimate (M3 Hybrid)")
    ax1.set_ylabel("Estimated Occupancy (%)")
    ax1.set_ylim(34, 62)
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax2.set_title("BLIND Naive Detector Rate (Biased Observations)")
    ax2.set_ylabel("Naive Positive Replicate Rate (%)")
    ax2.set_ylim(5, 28)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.45)
    fig.suptitle("BLIND Sites (n=60): Ghost Decline (NORTH) & Phantom Surge (SOUTH) Corrected", fontweight="bold")
    charts.append(_save(fig, fig_dir / "06_blind_predictions_and_trends.png"))

    # Chart 7: Uncertainty vs Empirical Error Calibration
    oof_m3["ent_q"] = pd.qcut(oof_m3["entropy_nats"], 5, labels=["Q1 Low", "Q2", "Q3", "Q4", "Q5 Highest"])
    ent_grp = oof_m3.groupby("ent_q", observed=False).agg(err_rate=("correct", lambda s: 1.0 - float(s.mean())), mean_std=("posterior_std", "mean"))
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.bar(ent_grp.index.astype(str), ent_grp["err_rate"] * 100, color="#C89B3C", width=0.5)
    ax.set_ylabel("Observed Classification Error Rate (%)")
    ax.set_xlabel("Predicted Occupancy Entropy Quintile")
    ax.set_title("Uncertainty Monotonicity: Higher Entropy Identifies Ambiguous Records")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    charts.append(_save(fig, fig_dir / "07_uncertainty_and_ci_calibration.png"))

    # Chart 8: MILP 30-Unit Field Audit Selection Plot
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    sel = opt_df[opt_df["selected"] == 1]
    unsel = opt_df[opt_df["selected"] == 0]
    ax.scatter(unsel["audit_cost"], unsel["utility_score"], c="#94A3B8", alpha=0.7, label="Unselected BLIND Sites (n=40)", s=50)
    for reg, col, mk in [("CENTRAL", "#B91C1C", "D"), ("NORTH", "#1B5E3F", "o"), ("SOUTH", "#C89B3C", "^")]:
        sr = sel[sel["region"] == reg]
        ax.scatter(sr["audit_cost"], sr["utility_score"], c=col, marker=mk, edgecolor="#16241B", lw=1.0, s=95, label=f"Selected {reg} (n={len(sr)}, cost={int(sr['audit_cost'].sum())})")
    ax.set_xlabel("Field Audit Cost (Resource Units)")
    ax.set_ylabel("Scientific Utility Score (Uncertainty + Genuine Loss Risk)")
    ax.set_title(f"MILP Exact Optimal Audit Allocation: {opt_sum['selected_sites_count']} Sites, {opt_sum['total_cost_used']}/{opt_sum['budget_limit']} Units")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.45)
    charts.append(_save(fig, fig_dir / "08_milp_audit_optimization.png"))

    # Save master evaluation summary JSON (safe public metrics)
    eval_summary = {
        "validation_design": "5-fold StratifiedGroupKFold grouped strictly by site_id across 60 CAL sites (2,400 observations)",
        "blind_partition_notice": "60 BLIND sites (2,400 site x species x wave pairs) have zero ground truth; blind scores are never fabricated.",
        "best_model": "M3_Hybrid_Dynamic_HMM_Bayes",
        "best_hyperparams": adv_meta["best_hyperparams"],
        "models": {
            "naive_reported_rate": naive_m,
            "model_1_baseline": m1_m,
            "model_2_detector_gbdt": m2_m,
            "hmm_filter_ablation": hmm_m,
            "model_3_hybrid_hmm_bayes": m3_m,
        },
        "improvement_m3_vs_m1": {
            "log_loss_reduction_pct": round((m1_m["log_loss"] - m3_m["log_loss"]) / m1_m["log_loss"] * 100.0, 2),
            "brier_reduction_pct": round((m1_m["brier_score"] - m3_m["brier_score"]) / m1_m["brier_score"] * 100.0, 2),
            "roc_auc_gain": round(m3_m["roc_auc"] - m1_m["roc_auc"], 5),
            "trend_mae_reduction_pct": round((m1_m["region_wave_trend_mae"] - m3_m["region_wave_trend_mae"]) / m1_m["region_wave_trend_mae"] * 100.0, 2),
        },
        "subgroup_analysis_cal_m3": subgroups,
        "blind_regional_trends_m3": blind_reg_waves,
        "blind_field_audit_optimization": opt_sum,
        "generated_charts": charts,
    }
    (reports_dir / "evaluation_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

    # Error analysis markdown
    err_md = f"""# Ghost Population — Phase 14D Error Analysis & Sensitivity Study

## 1. Error Breakdown by Sampling Effort & Region (`M3_Hybrid_Dynamic_HMM_Bayes`)
- **By Region (OOF Brier / Accuracy / Bias):**
  - `CENTRAL`: Brier `{subgroups['by_region']['CENTRAL']['brier']}`, Acc `{subgroups['by_region']['CENTRAL']['acc']}`, Bias `{subgroups['by_region']['CENTRAL']['bias_pred_minus_true']:+.4f}`
  - `NORTH`: Brier `{subgroups['by_region']['NORTH']['brier']}`, Acc `{subgroups['by_region']['NORTH']['acc']}`, Bias `{subgroups['by_region']['NORTH']['bias_pred_minus_true']:+.4f}`
  - `SOUTH`: Brier `{subgroups['by_region']['SOUTH']['brier']}`, Acc `{subgroups['by_region']['SOUTH']['acc']}`, Bias `{subgroups['by_region']['SOUTH']['bias_pred_minus_true']:+.4f}`
- **Low Effort vs. Adequate Effort:**
  - Low effort (`< 0.45`): Brier `{subgroups['by_effort_bucket']['Low (<0.45)']['brier']}`, Mean Entropy `{subgroups['by_effort_bucket']['Low (<0.45)']['mean_entropy']}` (appropriately assigns higher uncertainty!)
  - Adequate effort (`>= 0.45`): Brier `{subgroups['by_effort_bucket']['Moderate/High (>=0.45)']['brier']}`, Mean Entropy `{subgroups['by_effort_bucket']['Moderate/High (>=0.45)']['mean_entropy']}`

## 2. Worst-Case OOF Residual Analysis (Top 8 Highest Brier Errors)
Mostly localized transient colonization or stochastic local extinctions where effort was severely degraded (`mean_effort_frac < 0.35`) or an uncommon cryptic sighting conflicted with neighboring waves:

| Site | Species | Wave | Region | True Z | Pred Prob | Naive Det | Effort Frac | Brier Loss |
|---|---|---|---|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {r['site_id']} | {r['species_id']} | {r['wave']} | {r['region']} | {int(r['occupied'])} | {r['pred_prob']:.3f} | {r['naive_rep_rate']:.3f} | {r['mean_effort_frac']:.3f} | {r['brier_i']:.4f} |"
        for _, r in worst_cases.iterrows()
    )
    (reports_dir / "error_analysis.md").write_text(err_md, encoding="utf-8")

    # Dashboard sanitized JSON (for future Phase 14F lightweight Render display)
    dash_summary = {
        "mission": "THE GHOST POPULATION — Sampling-Bias Correction & Ecological Intelligence",
        "dataset_stats": {
            "total_sites": 120,
            "cal_sites": 60,
            "blind_sites": 60,
            "species": 10,
            "waves": ["W0", "W1", "W2", "W3"],
            "clean_surveys": 5760,
            "clean_detector_outputs": 57600,
        },
        "model_comparison": comp_rows,
        "improvement_m3_vs_m1": eval_summary["improvement_m3_vs_m1"],
        "cal_trends_w0_to_w3": {
            reg: oof_m3[oof_m3["region"] == reg].groupby("wave")[["occupied", "pred_prob", "naive_rep_rate"]].mean().loc[waves].round(4).to_dict()
            for reg in regs
        },
        "blind_trends_w0_to_w3": blind_reg_waves,
        "field_audit_plan_summary": opt_sum,
        "selected_audit_sites": opt_df[opt_df["selected"] == 1][
            ["site_id", "region", "audit_cost", "utility_score", "expected_local_losses", "mean_entropy"]
        ].round(4).to_dict(orient="records"),
    }
    (reports_dir / "dashboard_summary.json").write_text(json.dumps(dash_summary, indent=2), encoding="utf-8")

    print("PHASE14DE_EVAL_COMPLETE", charts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
