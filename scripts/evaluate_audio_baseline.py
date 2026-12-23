"""Evaluate Phase 4B audio model strictly on audio_validation and export evidence."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.audio.evaluator import evaluate_audio_validation  # noqa: E402
from echoes.audio.evidence import (  # noqa: E402
    build_audio_train_oof_plan,
    export_audio_validation_evidence,
)


def main() -> int:
    model_dir = PROJECT_ROOT / "models" / "trained" / "audio_baseline"
    reports_dir = PROJECT_ROOT / "reports"

    metrics = evaluate_audio_validation(
        project_root=PROJECT_ROOT,
        model_dir=model_dir,
        reports_dir=reports_dir,
    )
    ev_n = export_audio_validation_evidence(
        validation_predictions_csv=reports_dir / "audio_validation_predictions.csv",
        output_jsonl=reports_dir / "audio_validation_evidence.jsonl",
    )
    oof_df = build_audio_train_oof_plan(
        audio_train_csv=PROJECT_ROOT / "datasets" / "splits" / "audio_train.csv",
        output_csv=PROJECT_ROOT / "datasets" / "splits" / "audio_train_oof_plan.csv",
        n_splits=5,
    )
    print(
        f"Audio validation complete: rec_acc={metrics['recording_accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, ece={metrics['expected_calibration_error']:.5f}, "
        f"evidence_rows={ev_n}, oof_plan_rows={len(oof_df)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
