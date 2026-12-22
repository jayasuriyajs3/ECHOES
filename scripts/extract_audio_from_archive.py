"""Fallback CLI to selectively extract target audio from a Kaggle selective ZIP or full archive."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.audio_downloader import (  # noqa: E402
    export_remaining_audio_manifest,
    extract_audio_from_archive,
)
from echoes.ingestion.registry import build_unified_dataset_registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Selectively extract target species audio from birdclef-2024 or Kaggle selective ZIP"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="Path to downloaded ZIP archive (selective Kaggle Notebook ZIP or birdclef-2024.zip)",
    )
    parser.add_argument(
        "--skip-registry-rebuild",
        action="store_true",
        help="Skip rebuilding datasets/metadata/dataset_registry.csv after extraction.",
    )
    args = parser.parse_args()

    meta_dir = PROJECT_ROOT / "datasets" / "metadata"
    manifest_csv = meta_dir / "audio_download_manifest.csv"
    status_csv = meta_dir / "audio_download_status.csv"
    remaining_csv = meta_dir / "remaining_audio_files.csv"
    image_manifest_csv = meta_dir / "image_download_manifest.csv"
    registry_csv = meta_dir / "dataset_registry.csv"

    _, summary = extract_audio_from_archive(
        archive_zip=args.archive,
        manifest_csv=manifest_csv,
        status_csv=status_csv,
        project_root=PROJECT_ROOT,
    )
    remaining_df = export_remaining_audio_manifest(manifest_csv, status_csv, remaining_csv)
    print(f"Selective archive extraction summary: {summary}")
    print(f"Remaining audio rows: {len(remaining_df)} -> {remaining_csv}")

    if not args.skip_registry_rebuild:
        reg_df, reg_sum = build_unified_dataset_registry(
            audio_status_csv=status_csv,
            image_manifest_csv=image_manifest_csv,
            project_root=PROJECT_ROOT,
            audio_manifest_csv=manifest_csv,
        )
        reg_df.to_csv(registry_csv, index=False, encoding="utf-8")
        print(f"Rebuilt dataset registry ({len(reg_df)} rows): {registry_csv} | {reg_sum}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
