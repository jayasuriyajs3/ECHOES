"""Rebuild the unified ECHOES dataset registry across Phase 3A and Phase 3B sources."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.registry import build_unified_dataset_registry  # noqa: E402


def main() -> int:
    meta_dir = PROJECT_ROOT / "datasets" / "metadata"
    out_csv = meta_dir / "dataset_registry.csv"

    reg_df, summary = build_unified_dataset_registry(
        audio_status_csv=meta_dir / "audio_download_status.csv",
        image_manifest_csv=meta_dir / "image_download_manifest.csv",
        project_root=PROJECT_ROOT,
        audio_manifest_csv=meta_dir / "audio_download_manifest.csv",
        esc50_manifest_csv=meta_dir / "esc50_manifest.csv",
        soundscape_manifest_csv=meta_dir / "soundscape_manifest.csv",
        camera_trap_manifest_csv=meta_dir / "camera_trap_manifest.csv",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    reg_df.to_csv(out_csv, index=False, encoding="utf-8")

    print(f"Wrote: {out_csv}")
    print(f"Registry summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
