"""CLI to selectively acquire and validate ~300 LILA Caltech Camera Traps images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.camera_traps import (  # noqa: E402
    acquire_caltech_camera_traps,
    build_caltech_sampling_plan,
    ensure_caltech_metadata,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire Caltech Camera Traps evaluation subset")
    parser.add_argument("--per-bucket", type=int, default=60, help="Images per evaluation bucket (default: 60)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent image fetch threads (default: 6)")
    args = parser.parse_args()

    cam_root = PROJECT_ROOT / "datasets" / "raw" / "images" / "camera_traps"
    meta_dir = cam_root / "metadata"
    bbox_json, img_json = ensure_caltech_metadata(meta_dir)
    plan_df = build_caltech_sampling_plan(bbox_json, img_json, per_bucket_target=args.per_bucket)
    result_df = acquire_caltech_camera_traps(plan_df, cam_root, PROJECT_ROOT, max_workers=args.workers)

    manifest_csv = PROJECT_ROOT / "datasets" / "metadata" / "camera_trap_manifest.csv"
    analysis_json = PROJECT_ROOT / "reports" / "camera_trap_analysis.json"
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    analysis_json.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(manifest_csv, index=False, encoding="utf-8")

    valid_df = result_df[result_df["validation_status"] == "VALID"]
    summary = {
        "dataset_source": "LILA-CaltechCameraTraps",
        "source_url": "https://lila.science/datasets/caltech-camera-traps",
        "requested_images": int(len(result_df)),
        "validated_images": int(len(valid_df)),
        "failed_images": int((result_df["validation_status"] != "VALID").sum()),
        "bucket_distribution": valid_df["scenario_bucket"].value_counts().to_dict(),
        "unique_locations": int(valid_df["location"].nunique()),
        "unique_sequences": int(valid_df["seq_id"].nunique()),
        "bird_tagged_images": int(valid_df["categories"].str.contains("bird", na=False).sum()),
        "empty_frame_images": int((valid_df["scenario_bucket"] == "EMPTY_FRAME").sum()),
        "sha256_duplicates": int(valid_df["sha256"].replace("", None).dropna().duplicated().sum()),
        "total_storage_mb": round(float(valid_df["file_size_bytes"].fillna(0).sum()) / (1024**2), 2),
    }
    analysis_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Camera-trap validated: {summary['validated_images']}/{summary['requested_images']} ({summary['total_storage_mb']} MB)")
    print(f"Buckets: {summary['bucket_distribution']}")
    print(f"Wrote: {manifest_csv} and {analysis_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
