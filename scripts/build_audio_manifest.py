"""Generate datasets/metadata/audio_download_manifest.csv for the 14 selected species."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.manifest import build_audio_download_manifest  # noqa: E402


def main() -> int:
    train_csv = PROJECT_ROOT / "datasets" / "metadata" / "train_metadata.csv"
    species_yaml = PROJECT_ROOT / "configs" / "species.yaml"
    out_csv = PROJECT_ROOT / "datasets" / "metadata" / "audio_download_manifest.csv"

    manifest_df, summary = build_audio_download_manifest(train_csv, species_yaml)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(out_csv, index=False, encoding="utf-8")

    print(f"Wrote: {out_csv}")
    print(
        f"Total={summary['total_selected_recordings']} | "
        f"Known={summary['known_recordings']} "
        f"(Clean={summary['clean_known_eligible_recordings']}, Quarantined={summary['quarantined_recordings']}) | "
        f"Unfamiliar={summary['unfamiliar_recordings']} | "
        f"DupSourceIDs={summary['duplicate_source_ids']} | DupURLs={summary['duplicate_urls']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
