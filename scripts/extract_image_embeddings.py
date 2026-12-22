"""Extract 1280-D EfficientNet-B0 visual embeddings for image_train and image_validation only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.vision.embeddings import extract_train_val_embeddings  # noqa: E402


def main() -> int:
    meta = extract_train_val_embeddings(
        project_root=PROJECT_ROOT,
        model_dir=PROJECT_ROOT / "models" / "trained" / "image_baseline",
        embeddings_dir=PROJECT_ROOT / "datasets" / "processed" / "embeddings",
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
