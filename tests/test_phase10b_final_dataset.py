"""Phase 10B automated tests for final curated fine-tuning dataset, chat SFT export & API."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.config import BackendSettings
from backend.app.main import create_app
from echoes.adaption.final_curator import _validate_chat_record, export_autoscientist_two_column_dataset
from echoes.adaption.validator import VALID_ASSESSMENTS
from echoes.ecology.plausibility import HOLDOUT_UNFAMILIAR_SPECIES


def test_final_curated_dataset_invariants_and_exports() -> None:
    final_dir = PROJECT_ROOT / "datasets" / "adaption" / "final"
    std_jsonl = final_dir / "echoes_finetune.jsonl"
    std_csv = final_dir / "echoes_finetune.csv"
    chat_jsonl = final_dir / "echoes_finetune_chat.jsonl"
    prov_csv = final_dir / "final_provenance.csv"
    summary_json = final_dir / "final_dataset_summary.json"
    report_md = PROJECT_ROOT / "reports" / "phase10b_final_dataset_report.md"

    for p in (std_jsonl, std_csv, chat_jsonl, prov_csv, summary_json, report_md):
        assert p.is_file(), f"Missing required Phase 10B deliverable: {p}"

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary["adaption_ai_inference_connected"] is False
    assert summary["fine_tuning_started"] is False
    assert summary["composition"]["original_training_total"] == 1709
    assert summary["composition"]["baseline_retained"] == 1502
    assert summary["composition"]["enhanced_incorporated"] == 207
    assert summary["composition"]["final_dataset_total"] == 1709
    assert summary["validation"]["unique_contexts"] == 1709
    assert summary["validation"]["duplicate_contexts"] == 0
    assert summary["validation"]["holdout_rows"] == 342
    assert summary["validation"]["holdout_leakage_count"] == 0
    assert summary["validation"]["unfamiliar_species_leakage_count"] == 0
    assert summary["validation"]["ground_truth_leak_in_inputs_count"] == 0
    assert summary["validation"]["validation_error_count"] == 0
    assert summary["fine_tuning_readiness"]["ready_for_offline_sft"] is True

    # Inspect charts generated
    fig_dir = PROJECT_ROOT / "reports" / "figures" / "phase10b"
    assert (fig_dir / "phase10b_curation_pipeline_funnel.png").is_file()
    assert (fig_dir / "phase10b_final_species_and_assessment.png").is_file()
    assert (fig_dir / "phase10b_rejection_diagnostics.png").is_file()

    # Verify JSONL & holdout isolation directly
    holdout_ctx = {
        json.loads(line)["context"]
        for line in (PROJECT_ROOT / "datasets" / "adaption" / "input" / "echoes_instructions_dev_holdout.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    assert len(holdout_ctx) == 342

    std_rows = [json.loads(l) for l in std_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    chat_rows = [json.loads(l) for l in chat_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    prov_df = pd.read_csv(prov_csv)
    csv_df = pd.read_csv(std_csv)

    assert len(std_rows) == 1709
    assert len(chat_rows) == 1709
    assert len(prov_df) == 1709
    assert len(csv_df) == 1709
    assert int((prov_df["origin_source"] == "baseline_original").sum()) == 1502
    assert int((prov_df["origin_source"] == "adaption_enhanced").sum()) == 207

    seen: set[str] = set()
    for idx, (row, chat_row) in enumerate(zip(std_rows, chat_rows)):
        assert {"prompt", "context", "completion"}.issubset(row.keys())
        ctx = row["context"]
        assert ctx not in seen
        assert ctx not in holdout_ctx
        seen.add(ctx)
        comp = json.loads(row["completion"])
        assert comp["assessment"] in VALID_ASSESSMENTS
        assert comp["candidate_species"] not in HOLDOUT_UNFAMILIAR_SPECIES
        assert _validate_chat_record(chat_row), f"Malformed chat record at row {idx}"


def test_api_exposes_phase10b_final_curated_metrics(tmp_path: Path) -> None:
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{(tmp_path / 'api_phase10b.db').as_posix()}",
        preload_models_on_startup=True,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r = tc.get("/api/adaption/metrics")
        assert r.status_code == 200
        data = r.json()["data"]
        assert data["adaption_ai_connected"] is False
        fc = data["final_curated_dataset"]
        assert fc["available"] is True
        assert fc["composition"]["baseline_retained"] == 1502
        assert fc["composition"]["enhanced_incorporated"] == 207
        assert fc["composition"]["final_dataset_total"] == 1709
        assert fc["validation"]["holdout_leakage_count"] == 0
        assert fc["validation"]["valid_chat_records"] == 1709

        mi = tc.get("/api/model-info")
        assert mi.status_code == 200
        ep = mi.json()["data"]["explanation_provider"]
        assert ep["adaption_ai_connected"] is False
        assert ep["adaption_dataset_validation"]["final_curated_dataset"]["composition"]["final_dataset_total"] == 1709


def test_autoscientist_two_column_exports_readback() -> None:
    report = export_autoscientist_two_column_dataset(project_root=PROJECT_ROOT, write_outputs=False)
    v = report["validation"]
    assert v["all_checks_passed"] is True
    assert v["jsonl_row_count"] == 1709
    assert v["csv_row_count"] == 1709
    assert v["csv_columns"] == ["prompt", "completion"]
    assert v["enhanced_records_preserved"] == 207
    assert v["holdout_leakage_count"] == 0
    assert v["duplicate_observation_contexts"] == 0
    assert v["invalid_completion_json_count"] == 0
