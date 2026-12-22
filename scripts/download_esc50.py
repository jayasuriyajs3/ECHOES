"""Download, extract, validate, and catalog the official ESC-50 noise dataset."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.esc50 import (  # noqa: E402
    build_esc50_manifest,
    download_esc50_archive,
    extract_esc50_archive,
)


def main() -> int:
    archive_path = PROJECT_ROOT / "datasets" / "interim" / "esc50_master.zip"
    esc50_dir = PROJECT_ROOT / "datasets" / "raw" / "noise" / "esc50"
    manifest_csv = PROJECT_ROOT / "datasets" / "metadata" / "esc50_manifest.csv"
    analysis_json = PROJECT_ROOT / "reports" / "esc50_analysis.json"

    download_esc50_archive(archive_path)
    extract_esc50_archive(archive_path, esc50_dir)
    manifest_df, summary = build_esc50_manifest(esc50_dir, PROJECT_ROOT)

    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    analysis_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_csv, index=False, encoding="utf-8")
    analysis_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"ESC-50 validated: {summary['validated_audio_count']}/{summary['total_metadata_rows']} clips")
    print(f"Group distribution: {summary['group_distribution']}")
    print(f"Clean non-bird augmentation eligible: {summary['clean_non_bird_augmentation_eligible']}")
    print(f"Wrote: {manifest_csv} and {analysis_json}")
    return 0 if summary["invalid_audio_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
