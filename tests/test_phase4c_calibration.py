"""Phase 4C automated tests for calibration, cross-fitting isolation, selective risk, and non-leakage."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.evaluation.analysis import (  # noqa: E402
    build_cross_modal_comparison,
    evaluate_selective_prediction,
)
from echoes.evaluation.calibration import (  # noqa: E402
    apply_temperature_scaling,
    compute_brier_score,
    compute_nll,
    cross_fit_temperature_scaling,
    fit_temperature_scaling,
)


def test_temperature_scaling_positive_constraint_and_ranking_preservation() -> None:
    rng = np.random.default_rng(42)
    # Overconfident logits (too large scale)
    raw_logits = rng.normal(0.0, 3.5, size=(120, 5))
    targets = raw_logits.argmax(axis=1).copy()
    # Flip 20% labels to induce calibration pressure T > 1
    flip = rng.choice(120, size=24, replace=False)
    targets[flip] = (targets[flip] + 1) % 5

    opt_t = fit_temperature_scaling(raw_logits, targets)
    assert opt_t > 0.0
    assert opt_t > 1.0  # Should soften overconfident predictions

    uncal = apply_temperature_scaling(raw_logits, 1.0)
    cal = apply_temperature_scaling(raw_logits, opt_t)

    assert np.allclose(cal.sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(uncal.argmax(axis=1), cal.argmax(axis=1))
    assert np.array_equal(np.argsort(-uncal, axis=1), np.argsort(-cal, axis=1))
    assert compute_nll(cal, targets) <= compute_nll(uncal, targets) + 1e-6

    with pytest.raises(ValueError):
        apply_temperature_scaling(raw_logits, 0.0)
    with pytest.raises(ValueError):
        apply_temperature_scaling(raw_logits, -1.5)


def test_cross_fitting_isolation_and_metric_calculations() -> None:
    rng = np.random.default_rng(123)
    logits = rng.normal(0.0, 2.5, size=(100, 4))
    targets = rng.integers(0, 4, size=100)
    groups = np.array([f"grp_{i // 5}" for i in range(100)])  # 20 distinct contributor groups

    res = cross_fit_temperature_scaling(logits, targets, groups, n_splits=5, seed=42)
    assert res["fold_group_leakage"] == 0
    assert res["class_rankings_preserved_oof"] is True
    assert res["class_rankings_preserved_full"] is True
    assert res["predicted_labels_preserved"] is True
    assert len(res["cross_fitted_fold_temperatures"]) == 5
    assert all(t > 0.0 for t in res["cross_fitted_fold_temperatures"])
    assert 0.0 <= res["cross_fitted_calibrated"]["brier_score"] <= 2.0
    assert compute_brier_score(res["uncalibrated_probs"], targets) >= 0.0


def test_selective_prediction_thresholds_and_cross_modal_table() -> None:
    probs = np.array(
        [
            [0.95, 0.05],
            [0.85, 0.15],
            [0.55, 0.45],
            [0.42, 0.58],  # wrong if target=0
        ]
    )
    targets = np.array([0, 0, 0, 0])
    sel = evaluate_selective_prediction(probs, targets, modality="image", calibration_state="uncalibrated")
    assert set(sel["threshold"]) == {round(0.40 + 0.05 * i, 2) for i in range(12)}
    row_90 = sel[sel["threshold"] == 0.90].iloc[0]
    assert row_90["coverage"] == pytest.approx(0.25)
    assert row_90["accepted_accuracy"] == pytest.approx(1.0)
    assert row_90["selective_risk"] == pytest.approx(0.0)
    assert row_90["correct_rejected"] == 2

    rep_i = pd.DataFrame([{"species_code": "sp1", "common_name": "One", "scientific_name": "S1", "precision": 0.9, "recall": 0.8, "f1_score": 0.85, "support": 10}])
    rep_a = pd.DataFrame([{"species_code": "sp1", "common_name": "One", "scientific_name": "S1", "precision": 0.7, "recall": 0.7, "f1_score": 0.70, "support": 12}])
    pred_i = pd.DataFrame([{"ground_truth_species": "sp1", "correct": True, "confidence": 0.9}])
    pred_a = pd.DataFrame([{"ground_truth_species": "sp1", "correct": False, "confidence": 0.8}])
    comp = build_cross_modal_comparison(rep_i, rep_a, pred_i, pred_a)
    assert comp.iloc[0]["stronger_modality"] == "IMAGE"
    assert comp.iloc[0]["image_high_conf_errors"] == 0
    assert comp.iloc[0]["audio_high_conf_errors"] == 1


def test_workspace_phase4c_outputs_and_no_test_exposure() -> None:
    metrics_path = PROJECT_ROOT / "reports" / "calibration_metrics.json"
    if not metrics_path.is_file():
        pytest.skip("Phase 4C calibration outputs not generated yet")

    cal = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert cal["image"]["n_observations"] == 231
    assert cal["audio"]["n_observations"] == 239
    assert cal["image"]["fold_group_leakage"] == 0
    assert cal["audio"]["fold_group_leakage"] == 0
    assert cal["image"]["predicted_labels_preserved"] is True
    assert cal["audio"]["predicted_labels_preserved"] is True
    assert cal["image"]["final_full_val_temperature"] > 0
    assert cal["audio"]["final_full_val_temperature"] > 0

    # Ensure independent image and audio checkpoints & test sets were never overwritten or touched in OOF plans
    img_oof = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_train_oof_plan.csv")
    aud_oof = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "audio_train_oof_plan.csv")
    img_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_test.csv")
    aud_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "audio_test.csv")
    assert set(img_oof["observation_id"]).isdisjoint(set(img_test["observation_id"]))
    assert set(aud_oof["observation_id"]).isdisjoint(set(aud_test["observation_id"]))

    # Ensure all expected Phase 4C reports exist
    for rel in (
        "reports/calibration_report.md",
        "reports/calibration_metrics.json",
        "reports/baseline_comparison.csv",
        "reports/model_error_analysis.md",
        "reports/selective_prediction_analysis.csv",
        "reports/adaption_readiness.md",
    ):
        assert (PROJECT_ROOT / rel).is_file(), f"Missing {rel}"
