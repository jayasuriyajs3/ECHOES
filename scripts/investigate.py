"""Standalone ECHOES wildlife observation inference CLI (image, audio, or multimodal)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.investigation.service import investigate_observation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ECHOES Phase 5+6 open-set, fusion, ecology & investigation inference."
    )
    parser.add_argument("--image", type=str, default=None, help="Path to bird/camera-trap image file.")
    parser.add_argument("--audio", type=str, default=None, help="Path to wildlife audio file (.ogg/.wav/.flac).")
    parser.add_argument("--lat", type=float, default=None, help="Optional latitude in decimal degrees.")
    parser.add_argument("--lon", type=float, default=None, help="Optional longitude in decimal degrees.")
    parser.add_argument("--date", type=str, default=None, help="Optional observation date (YYYY-MM-DD).")
    parser.add_argument("--month", type=int, default=None, help="Optional observation month (1-12).")
    parser.add_argument("--elevation", type=float, default=None, help="Optional elevation in meters.")
    parser.add_argument("--habitat", type=str, default=None, help="Optional habitat descriptor.")
    parser.add_argument("--obs-id", type=str, default=None, help="Optional observation identifier.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Inference device.")
    parser.add_argument("--include-embeddings", action="store_true", help="Include 1280-D embeddings in JSON.")
    parser.add_argument("--json-out", type=str, default=None, help="Optional file path to save JSON output.")
    args = parser.parse_args()

    if not args.image and not args.audio:
        parser.error("Provide at least one of --image or --audio.")

    res = investigate_observation(
        image_path=args.image,
        audio_path=args.audio,
        latitude=args.lat,
        longitude=args.lon,
        observation_date=args.date,
        month=args.month,
        elevation=args.elevation,
        habitat=args.habitat,
        observation_id=args.obs_id,
        include_embeddings=args.include_embeddings,
        project_root=PROJECT_ROOT,
        device=args.device,
    )
    payload_str = res.model_dump_json(indent=2)
    print(payload_str)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload_str, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
