"""Extract recording-level 1280-D audio embeddings for audio_train and audio_validation only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.audio.embeddings import extract_audio_train_val_embeddings  # noqa: E402


def main() -> int:
    meta = extract_audio_train_val_embeddings(
        project_root=PROJECT_ROOT,
        model_dir=PROJECT_ROOT / "models" / "trained" / "audio_baseline",
        embeddings_dir=PROJECT_ROOT / "datasets" / "processed" / "embeddings",
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
