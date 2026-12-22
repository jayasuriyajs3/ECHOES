"""Evaluate the trained Phase 4A EfficientNet-B0 model strictly on image_validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.vision.evaluator import evaluate_image_validation  # noqa: E402
from echoes.vision.evidence import (  # noqa: E402
    GroupedTrainOutOfFoldPipeline,
    export_validation_evidence_for_analysis,
)


def main() -> int:
    model_dir = PROJECT_ROOT / "models" / "trained" / "image_baseline"
    reports_dir = PROJECT_ROOT / "reports"

    metrics = evaluate_image_validation(
        project_root=PROJECT_ROOT,
        model_dir=model_dir,
        reports_dir=reports_dir,
    )
    ev_count = export_validation_evidence_for_analysis(
        validation_predictions_csv=reports_dir / "image_validation_predictions.csv",
        output_jsonl=reports_dir / "image_validation_evidence.jsonl",
    )

    # Save grouped TRAIN-only OOF fold plan structure without running multi-fold GPU training
    oof_pipe = GroupedTrainOutOfFoldPipeline(
        train_manifest_csv=PROJECT_ROOT / "datasets" / "splits" / "image_train.csv",
        n_splits=5,
    )
    fold_df = oof_pipe.generate_fold_plan()
    assert oof_pipe.verify_zero_group_leakage(fold_df)
    fold_df[["observation_id", "species_code", "split_group_id", "oof_fold_id"]].to_csv(
        PROJECT_ROOT / "datasets" / "splits" / "image_train_oof_plan.csv",
        index=False,
    )

    print(
        f"Validation evaluation complete: acc={metrics['accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, ece={metrics['expected_calibration_error']:.5f}, "
        f"evidence_rows={ev_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
