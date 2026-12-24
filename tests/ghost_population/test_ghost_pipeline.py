"""Independent automated tests for The Ghost Population bonus challenge (Phases 14A-14F)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ghost_population.datasets.loader import load_raw_tables, partition_sites
from ghost_population.datasets.validator import parse_score_raw, validate_table_schemas
from ghost_population.evaluation.metrics import (
    evaluate_occupancy_predictions,
    expected_calibration_error,
    make_site_folds,
)
from ghost_population.inference.service import GhostPopulationService
from ghost_population.models.baseline import BaselineOccupancyModel
from ghost_population.models.hmm_bayes import DynamicHMMEnsembleModel
from ghost_population.optimization.site_selector import (
    score_sites_for_verification,
    solve_field_audit_milp,
)
from ghost_population.preprocessing.cleaner import clean_ghost_tables
from ghost_population.preprocessing.features import build_replicate_frame, build_site_wave_panel
from ghost_population.preprocessing.transformations import safe_logit, shannon_entropy_binary
from scripts.ghost_predict import validate_submission_bundle


def test_raw_schema_and_partition_isolation() -> None:
    raw_dir = PROJECT_ROOT / "datasets" / "ghost_challenge"
    if not raw_dir.is_dir():
        pytest.skip("Ghost challenge dataset directory unavailable in isolated CI checkout.")
    tables = load_raw_tables(raw_dir)
    checks = validate_table_schemas(tables)
    assert all(c["ok"] for c in checks)

    cal, blind = partition_sites(tables["sites"], tables["reference_occupancy"])
    assert len(cal) == 60
    assert len(blind) == 60
    assert set(cal).isdisjoint(set(blind))


def test_cleaning_normalization_dedup_bounds_and_outage_isolation() -> None:
    assert abs(parse_score_raw("19.93%") - 0.1993) < 1e-6
    assert np.isnan(parse_score_raw("bad-token"))

    raw = {
        "sites": pd.DataFrame(
            {
                "site_id": [" site-001 ", "SITE-002"],
                "region": ["central", " north "],
                "elevation_m": [1000, 1200],
                "initial_canopy": [0.7, 0.5],
                "initial_isolation": [0.2, 0.4],
                "audit_cost": [2, 3],
            }
        ),
        "species": pd.DataFrame(
            {
                "species_id": [" sp01 "],
                "guild": ["Canopy_Bird"],
                "audio_suitability": [0.6],
                "camera_suitability": [0.5],
                "conservation_weight": [3],
            }
        ),
        "habitat_by_wave": pd.DataFrame(
            {
                "site_id": ["site-001", "SITE-001", "SITE-001", "SITE-002"],
                "wave": [" w0 ", "W0", "w1", "W0"],
                "canopy_fraction": [0.7, 0.7, 1.27, np.nan],  # 1.27 OOB quarantined; W0 duplicated
                "fragmentation": [0.3, 0.3, 0.4, 0.5],
                "disturbance_index": [-0.25, 0.2, 0.2, 0.3],  # -0.25 OOB quarantined
                "water_availability": [0.6, 0.6, 0.5, 0.5],
            }
        ),
        "surveys": pd.DataFrame(
            {
                "survey_id": ["site-001-w0-v01", "SITE-001-W0-V01 ", "SITE-002-W0-V01"],
                "site_id": ["site-001", "SITE-001", "SITE-002"],
                "wave": ["w0", "W0", "W0"],
                "replicate": [1, 1, 1],
                "modality": [" audio ", "AUDIO", "camera"],
                "scheduled_minutes": [60, 60, 240],
                "active_minutes": [60.0, 60.0, 0.0],  # SITE-002 outage
                "noise_index": [0.2, 0.2, 0.5],
                "obstruction_index": [0.1, 0.1, 1.27],
                "rain_index": [0.0, 0.0, -0.25],
                "firmware": ["f1", "F1", "f2"],
                "time_of_day": [" dawn ", "DAWN", "night"],
            }
        ),
        "detector_outputs": pd.DataFrame(
            {
                "survey_id": ["site-001-w0-v01", "SITE-001-W0-V01", "SITE-002-W0-V01"],
                "species_id": ["sp01", " SP01 ", "SP01"],
                "reported_detection": ["true", "1", None],
                "model_score": ["82.50%", "0.825", None],
                "event_count": ["3", "3", "-1"],
            }
        ),
        "reference_occupancy": pd.DataFrame(
            {
                "site_id": ["SITE-001", "SITE-001"],
                "species_id": ["SP01", "SP01"],
                "wave": ["W0", "W1"],
                "occupied": [1, 1],
            }
        ),
    }

    cleaned = clean_ghost_tables(raw)
    assert len(cleaned.surveys) == 2
    assert len(cleaned.detector_outputs) == 2
    assert len(cleaned.habitat_by_wave) == 3
    assert cleaned.report["orphan_detector_rows_after_normalization"] == 0
    assert cleaned.report["structural_outage_surveys"] == 1
    assert cleaned.report["oob_quarantined_to_nan"]["detector_outputs"]["event_count"] == 1

    # SITE-002 outage survey must preserve NaN detector output rather than imputing fake 0 sighting
    out_row = cleaned.detector_outputs[cleaned.detector_outputs["survey_id"] == "SITE-002-W0-V01"].iloc[0]
    assert pd.isna(out_row["reported_detection"])
    assert pd.isna(out_row["model_score"])


def test_grouped_cv_leakage_prevention_and_metrics_math() -> None:
    # Calibration & metric sanity check
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    assert abs(expected_calibration_error(y_true, y_prob, n_bins=2) - 0.15) < 1e-6
    assert abs(float(safe_logit(0.5))) < 1e-9
    assert abs(float(shannon_entropy_binary(0.5)) - np.log(2.0)) < 1e-6

    # Check actual cached panel zero leakage if generated
    cache_panel = PROJECT_ROOT / "ghost_population" / "cache" / "site_wave_panel.pkl"
    if cache_panel.is_file():
        panel = pd.read_pickle(cache_panel)
        assert len(panel) == 4800
        cal = panel[panel["partition"] == "CAL"].copy().reset_index(drop=True)
        blind = panel[panel["partition"] == "BLIND"]
        assert len(cal) == 2400
        assert len(blind) == 2400
        assert blind["occupied"].isna().all()
        folds = make_site_folds(cal, n_splits=5, seed=2026)
        for f in range(5):
            tr_sites = set(cal.loc[folds != f, "site_id"])
            va_sites = set(cal.loc[folds == f, "site_id"])
            assert tr_sites.isdisjoint(va_sites)


def test_synthetic_end_to_end_models_reproducibility() -> None:
    rng = np.random.default_rng(42)
    sites_rows = []
    hab_rows = []
    surv_rows = []
    det_rows = []
    ref_rows = []
    regions = ["CENTRAL", "NORTH", "SOUTH"]
    for idx in range(1, 16):  # 15 synthetic sites
        sid = f"SITE-{idx:03d}"
        reg = regions[(idx - 1) % 3]
        sites_rows.append(
            {
                "site_id": sid,
                "region": reg,
                "elevation_m": 900 + idx * 20,
                "initial_canopy": 0.65,
                "initial_isolation": 0.3,
                "audit_cost": 1 + (idx % 3),
            }
        )
        for wi, w in enumerate(["W0", "W1", "W2", "W3"]):
            hab_rows.append(
                {
                    "site_id": sid,
                    "wave": w,
                    "canopy_fraction": max(0.1, 0.7 - 0.08 * wi),
                    "fragmentation": min(0.9, 0.2 + 0.06 * wi),
                    "disturbance_index": 0.3 + 0.04 * wi,
                    "water_availability": 0.6 - 0.05 * wi,
                }
            )
            occ = int((idx + wi) % 2 == 0)
            ref_rows.append({"site_id": sid, "species_id": "SP01", "wave": w, "occupied": occ})
            for rep in range(1, 5):
                sv_id = f"{sid}-{w}-V{rep:02d}"
                surv_rows.append(
                    {
                        "survey_id": sv_id,
                        "site_id": sid,
                        "wave": w,
                        "replicate": rep,
                        "modality": "audio" if rep % 2 else "camera",
                        "scheduled_minutes": 120,
                        "active_minutes": 120.0,
                        "noise_index": 0.25,
                        "obstruction_index": 0.25,
                        "rain_index": 0.2,
                        "firmware": "F2" if wi >= 2 else "F1",
                        "time_of_day": "dawn",
                    }
                )
                scr = float(np.clip(0.75 if occ else 0.15 + rng.normal(0, 0.05), 0.01, 0.99))
                det_rows.append(
                    {
                        "survey_id": sv_id,
                        "species_id": "SP01",
                        "reported_detection": "1" if scr > 0.5 else "0",
                        "model_score": f"{scr:.4f}",
                        "event_count": "2" if occ else "0",
                    }
                )

    raw = {
        "sites": pd.DataFrame(sites_rows),
        "species": pd.DataFrame(
            {
                "species_id": ["SP01"],
                "guild": ["canopy_bird"],
                "audio_suitability": [0.8],
                "camera_suitability": [0.5],
                "conservation_weight": [3],
            }
        ),
        "habitat_by_wave": pd.DataFrame(hab_rows),
        "surveys": pd.DataFrame(surv_rows),
        "detector_outputs": pd.DataFrame(det_rows),
        "reference_occupancy": pd.DataFrame(ref_rows),
    }
    cleaned = clean_ghost_tables(raw)
    rep_df = build_replicate_frame(cleaned)
    panel = build_site_wave_panel(cleaned, rep_df)

    base = BaselineOccupancyModel(seed=2026).fit(panel, panel["occupied"].to_numpy())
    p_base = base.predict_proba(panel)
    assert ((p_base >= 0.0) & (p_base <= 1.0)).all()

    m3_a = DynamicHMMEnsembleModel(n_bootstrap=4, seed=2026).fit(panel, rep_df)
    m3_b = DynamicHMMEnsembleModel(n_bootstrap=4, seed=2026).fit(panel, rep_df)
    out_a = m3_a.predict_detailed(panel, rep_df)
    out_b = m3_b.predict_detailed(panel, rep_df)
    assert np.allclose(out_a["pred_prob"].to_numpy(), out_b["pred_prob"].to_numpy(), atol=1e-7)
    metrics = evaluate_occupancy_predictions(panel, out_a["pred_prob"].to_numpy())
    assert 0.0 <= metrics["brier_score"] <= 1.0

    # MILP budget & constraint verification + infeasibility handling
    scored = score_sites_for_verification(out_a)
    opt_df, opt_sum = solve_field_audit_milp(scored, budget_units=15, min_sites_per_region=2)
    assert opt_sum["constraints_satisfied"] is True
    assert opt_sum["total_cost_used"] <= 15
    assert all(cnt >= 2 for cnt in opt_sum["region_counts"].values())
    with pytest.raises(RuntimeError):
        solve_field_audit_milp(scored, budget_units=2, min_sites_per_region=2)


def test_submission_validation_and_phase14f_service() -> None:
    pred_path = PROJECT_ROOT / "submissions" / "ghost_population" / "ghost_occupancy_predictions.csv"
    audit_path = PROJECT_ROOT / "submissions" / "ghost_population" / "ghost_field_audit_plan.csv"
    if not pred_path.is_file() or not audit_path.is_file():
        pytest.skip("Submission files not generated yet.")

    pred_df = pd.read_csv(pred_path)
    audit_df = pd.read_csv(audit_path)
    sites_df = pd.read_csv(PROJECT_ROOT / "datasets" / "ghost_challenge" / "sites.csv")
    ref_df = pd.read_csv(PROJECT_ROOT / "datasets" / "ghost_challenge" / "reference_occupancy.csv")
    cal, blind = partition_sites(sites_df, ref_df)
    res = validate_submission_bundle(pred_df, audit_df, expected_blind_sites=set(blind), cal_sites=set(cal))
    assert res["checks"]["all_passed"] is True

    svc = GhostPopulationService(PROJECT_ROOT)
    dash = svc.get_dashboard_summary()
    assert dash["field_audit_plan_summary"]["total_cost_used"] <= 30
    assert len(svc.get_model_comparison()) == 5
    unc = svc.get_uncertainty_diagnostics()
    assert unc["best_model"] == "M3_Hybrid_Dynamic_HMM_Bayes"
    plan = svc.get_field_audit_plan()
    assert plan["summary"]["constraints_satisfied"] is True
    manifest = svc.get_visualization_manifest()
    assert len(manifest["eda_figures"]) == 6
    assert len(manifest["result_figures"]) == 8

    # Empty & invalid panel handling
    with pytest.raises(ValueError):
        svc.predict(pd.DataFrame(), pd.DataFrame())
