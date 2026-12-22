"""Single-image CLI inference using the closed-set Phase 4A EfficientNet-B0 baseline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.preprocessing.image_processor import ImagePreprocessConfig, preprocess_image  # noqa: E402
from echoes.preprocessing.quality import assess_image_file  # noqa: E402
from echoes.vision.model import EfficientNetB0Classifier  # noqa: E402


def predict_single_image(
    image_path: Path,
    model_dir: Path | None = None,
) -> dict:
    """Run closed-set inference over the 10 known bird species on one image."""
    model_dir = model_dir or (PROJECT_ROOT / "models" / "trained" / "image_baseline")
    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    idx_to_species = {int(k): v for k, v in mapping["idx_to_species"].items()}
    sp_meta = mapping["species_metadata"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False)
    model = EfficientNetB0Classifier(
        num_classes=mapping["num_classes"],
        dropout_rate=float(ckpt.get("model_config", {}).get("dropout_rate", 0.3)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    qa = assess_image_file(image_path, compute_checksum=False)
    if qa["decoding_status"] != "OK":
        raise RuntimeError(f"Failed to decode image {image_path}: {qa['decoding_status']}")

    cfg = ImagePreprocessConfig(target_width=224, target_height=224, resize_mode="letterbox", norm_preset="imagenet")
    arr_chw, _ = preprocess_image(image_path, cfg)
    tensor = torch.from_numpy(arr_chw).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    probs = model.predict_probabilities(tensor).cpu().numpy()[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    order = np.argsort(-probs)
    top3 = [
        {
            "species_code": idx_to_species[int(idx)],
            "common_name": sp_meta[idx_to_species[int(idx)]]["common_name"],
            "scientific_name": sp_meta[idx_to_species[int(idx)]]["scientific_name"],
            "probability": round(float(probs[idx]), 5),
        }
        for idx in order[:3]
    ]
    top1 = top3[0]
    return {
        "image_path": str(image_path),
        "classifier_scope": "CLOSED_SET_10_KNOWN_SPECIES_BASELINE",
        "notice": (
            "Closed-set baseline across the 10 known training species only; "
            "unfamiliar species rejection is deferred to open-set modeling in Phase 5."
        ),
        "predicted_species": top1["species_code"],
        "common_name": top1["common_name"],
        "scientific_name": top1["scientific_name"],
        "confidence_score": top1["probability"],
        "top3_predictions": top3,
        "inference_time_ms": round(infer_ms, 3),
        "device": str(device),
        "image_quality": {
            "width": qa["width"],
            "height": qa["height"],
            "brightness_mean": qa["brightness_mean"],
            "contrast_std": qa["contrast_std"],
            "blur_laplacian_var": qa["blur_laplacian_var"],
            "quality_flags": qa["quality_flags"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-image closed-set baseline inference.")
    parser.add_argument("image_path", type=Path)
    args = parser.parse_args()
    result = predict_single_image(args.image_path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
