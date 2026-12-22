"""CLI to selectively download BirdCLEF 2024 audio recordings with rate-limit safety."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.audio_downloader import (  # noqa: E402
    download_audio_from_manifest,
    export_remaining_audio_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rate-limit-aware, balanced BirdCLEF 2024 audio downloader")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run mandatory pilot download (2 recordings per species = 28 recordings).",
    )
    parser.add_argument("--per-species", type=int, default=None, help="Optional cap of recordings per species.")
    parser.add_argument("--species", nargs="*", default=None, help="Optional list of species codes to download.")
    parser.add_argument("--workers", type=int, default=1, help="Worker thread count (default: 1).")
    parser.add_argument("--min-interval", type=float, default=2.5, help="Global minimum seconds between requests (default: 2.5).")
    parser.add_argument("--max-consecutive-429", type=int, default=5, help="Halt gracefully after N consecutive HTTP 429s.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    meta_dir = PROJECT_ROOT / "datasets" / "metadata"
    manifest_csv = meta_dir / "audio_download_manifest.csv"
    status_csv = meta_dir / "audio_download_status.csv"
    remaining_csv = meta_dir / "remaining_audio_files.csv"

    if not manifest_csv.is_file():
        print(f"ERROR: Run scripts/build_audio_manifest.py first; missing {manifest_csv}", file=sys.stderr)
        return 1

    limit = 2 if args.pilot else args.per_species
    species_filter = set(args.species) if args.species else None

    _, summary = download_audio_from_manifest(
        manifest_csv=manifest_csv,
        status_csv=status_csv,
        project_root=PROJECT_ROOT,
        per_species_limit=limit,
        species_filter=species_filter,
        max_workers=args.workers,
        min_interval_sec=args.min_interval,
        max_consecutive_rate_limits=args.max_consecutive_429,
    )
    remaining_df = export_remaining_audio_manifest(manifest_csv, status_csv, remaining_csv)
    print(f"Audio acquisition summary: {summary}")
    print(f"Remaining audio files exported ({len(remaining_df)} rows): {remaining_csv}")
    print(f"Status manifest: {status_csv}")
    if summary["halted_due_to_rate_limit"]:
        return 3
    return 0 if summary["failed_or_corrupt"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
