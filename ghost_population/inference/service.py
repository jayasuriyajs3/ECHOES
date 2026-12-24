"""Independent Phase 14F-ready inference and telemetry service interface for The Ghost Population.

Designed cleanly with zero FastAPI/React/CUDA/Render-heavy dependencies so future ECHOES backend
routers can serve either precomputed aggregate artifacts (<1 MB RAM) or light offline predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

import pandas as pd

from ghost_population.datasets.loader import load_ghost_config
from ghost_population.optimization.site_selector import (
    score_sites_for_verification,
    solve_field_audit_milp,
)


class GhostPopulationService:
    """Standalone service facade exposing model loading, inference, uncertainty, and audit results."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        self.cfg = load_ghost_config(self.project_root / "configs" / "ghost_population.yaml")
        self.reports_dir = self.project_root / self.cfg["paths"]["reports_dir"]
        self.art_dir = self.project_root / self.cfg["paths"]["artifacts_dir"]
        self.sub_dir = self.project_root / self.cfg["paths"]["submissions_dir"]
        self.out_dir = self.project_root / self.cfg["paths"]["outputs_dir"]
        self._estimator: Any = None

    def load_model(self) -> Any:
        """Load the calibrated M3_Hybrid_Dynamic_HMM_Bayes estimator lazily from gitignored artifacts."""
        if self._estimator is None:
            model_path = self.art_dir / "model3_hybrid_hmm.pkl"
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Ghost Population model artifact not found at {model_path}. Run scripts/ghost_train_advanced.py first."
                )
            with model_path.open("rb") as fh:
                self._estimator = pickle.load(fh)
        return self._estimator

    def predict(self, panel_df: pd.DataFrame, rep_df: pd.DataFrame) -> pd.DataFrame:
        """Run calibrated occupancy inference with entropy and 95% bootstrap credible bounds."""
        if panel_df.empty:
            raise ValueError("Cannot run Ghost Population inference on an empty site-wave panel.")
        est = self.load_model()
        return est.predict_detailed(panel_df, rep_df)

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Return lightweight sanitized aggregate telemetry safe for Render Free (<512 MB)."""
        p = self.reports_dir / "dashboard_summary.json"
        if not p.is_file():
            raise FileNotFoundError(f"Dashboard summary not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    def get_model_comparison(self) -> list[dict[str, Any]]:
        """Return grouped 5-fold CV comparison across Baseline, Detector GBDT, HMM ablation, and Hybrid."""
        p = self.reports_dir / "model_comparison.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Model comparison table not found: {p}")
        return pd.read_csv(p).to_dict(orient="records")

    def get_uncertainty_diagnostics(self) -> dict[str, Any]:
        """Return subgroup reliability, uncertainty buckets, and region-wave error breakdown."""
        p = self.reports_dir / "evaluation_summary.json"
        if not p.is_file():
            raise FileNotFoundError(f"Evaluation summary not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return {
            "best_model": data["best_model"],
            "subgroup_analysis_cal_m3": data["subgroup_analysis_cal_m3"],
            "blind_regional_trends_m3": data["blind_regional_trends_m3"],
        }

    def get_field_audit_plan(self) -> dict[str, Any]:
        """Return optimal 30-unit field-verification allocation and per-site utility rankings."""
        plan_csv = self.sub_dir / "ghost_field_audit_plan.csv"
        opt_sum = self.out_dir / "blind_site_optimization_summary.json"
        sites_list = pd.read_csv(plan_csv).to_dict(orient="records") if plan_csv.is_file() else []
        summary = json.loads(opt_sum.read_text(encoding="utf-8")) if opt_sum.is_file() else {}
        return {"summary": summary, "sites": sites_list}

    def get_visualization_manifest(self) -> dict[str, list[str]]:
        """List relative paths of verified EDA and result PNG charts."""
        eda = sorted(
            str(p.relative_to(self.project_root)).replace("\\", "/")
            for p in (self.project_root / self.cfg["paths"]["eda_figures_dir"]).glob("*.png")
        )
        res = sorted(
            str(p.relative_to(self.project_root)).replace("\\", "/")
            for p in (self.project_root / self.cfg["paths"]["results_figures_dir"]).glob("*.png")
        )
        return {"eda_figures": eda, "result_figures": res}

    def reoptimize_custom_budget(
        self,
        pred_panel: pd.DataFrame,
        budget_units: int = 30,
        min_sites_per_region: int = 2,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Re-solve MILP site selection for scenario what-if analysis."""
        scored = score_sites_for_verification(pred_panel)
        return solve_field_audit_milp(
            scored,
            budget_units=budget_units,
            min_sites_per_region=min_sites_per_region,
            regions=tuple(self.cfg["optimization"]["regions"]),
        )
