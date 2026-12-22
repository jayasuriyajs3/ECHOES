"""Create leakage-safe Phase 3D split manifests and update dataset_registry.csv."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.preprocessing.splitter import build_phase3d_splits, compute_file_sha256  # noqa: E402


def run_splitting(project_root: Path = PROJECT_ROOT, seed: int = 42) -> dict:
    meta_dir = project_root / "datasets" / "metadata"
    reports_dir = project_root / "reports"
    splits_dir = project_root / "datasets" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    species_cfg = yaml.safe_load((project_root / "configs" / "species.yaml").read_text(encoding="utf-8"))
    reg_df = pd.read_csv(meta_dir / "dataset_registry.csv", low_memory=False)
    audio_qa_df = pd.read_csv(reports_dir / "audio_quality_assessment.csv", low_memory=False)
    image_qa_df = pd.read_csv(reports_dir / "image_quality_assessment.csv", low_memory=False)
    esc50_df = pd.read_csv(meta_dir / "esc50_manifest.csv", low_memory=False)

    splits, reg_updated, summary = build_phase3d_splits(
        registry_df=reg_df,
        audio_qa_df=audio_qa_df,
        image_qa_df=image_qa_df,
        esc50_manifest_df=esc50_df,
        species_cfg=species_cfg,
        seed=seed,
    )

    manifest_checksums: dict[str, dict] = {}
    for name, df in splits.items():
        out_path = splits_dir / f"{name}.csv"
        df.to_csv(out_path, index=False)
        manifest_checksums[f"{name}.csv"] = {
            "rows": int(len(df)),
            "sha256": compute_file_sha256(out_path),
            "path": out_path.relative_to(project_root).as_posix(),
        }

    # Update unified dataset registry with split assignments
    reg_csv = meta_dir / "dataset_registry.csv"
    reg_updated.to_csv(reg_csv, index=False)

    summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    summary["manifest_checksums"] = manifest_checksums
    summary["registry_sha256"] = compute_file_sha256(reg_csv)

    summary_path = splits_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Created 14 Phase 3D split manifests in {splits_dir}; "
        f"unassigned_remaining={summary['unassigned_remaining']}; "
        f"leakage={summary['leakage_audit']}"
    )
    return summary


if __name__ == "__main__":
    run_splitting()
