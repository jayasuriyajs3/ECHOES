"""CLI to acquire and validate licensed iNaturalist bird images."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.image_downloader import acquire_inaturalist_images  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Selective iNaturalist image downloader")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run mandatory pilot download (2 images per species = 28 images).",
    )
    parser.add_argument("--known-target", type=int, default=150)
    parser.add_argument("--unfamiliar-target", type=int, default=50)
    parser.add_argument("--max-per-contributor", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    species_yaml = PROJECT_ROOT / "configs" / "species.yaml"
    manifest_csv = PROJECT_ROOT / "datasets" / "metadata" / "image_download_manifest.csv"
    failed_csv = PROJECT_ROOT / "reports" / "failed_image_downloads.csv"

    pilot_n = 2 if args.pilot else None
    _, summary = acquire_inaturalist_images(
        species_yaml_path=species_yaml,
        manifest_csv=manifest_csv,
        failed_csv=failed_csv,
        project_root=PROJECT_ROOT,
        known_target=args.known_target,
        unfamiliar_target=args.unfamiliar_target,
        pilot_per_species=pilot_n,
        max_per_contributor=args.max_per_contributor,
    )
    print(f"Image acquisition summary: {summary}")
    print(f"Manifest: {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
