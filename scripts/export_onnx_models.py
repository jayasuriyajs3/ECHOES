"""Export frozen ECHOES EfficientNet-B0 image & audio checkpoints to standalone ONNX files.

Preserves exact classification logits AND 1280-D embeddings required for open-set recognition.
Does not retrain or modify existing PyTorch checkpoints.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import onnx
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.audio.model import EfficientNetB0AudioMIL
from echoes.vision.model import EfficientNetB0Classifier


class _ImageOnnxWrapper(nn.Module):
    def __init__(self, model: EfficientNetB0Classifier) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_with_embeddings(x)


class _AudioSegmentOnnxWrapper(nn.Module):
    def __init__(self, model: EfficientNetB0AudioMIL) -> None:
        super().__init__()
        self.model = model

    def forward(self, x_seg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_segments(x_seg)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _export_single_file(
    wrapper: nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    input_name: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data_sidecar = Path(str(output_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=["logits", "embeddings"],
        dynamic_axes={
            input_name: {0: "batch"},
            "logits": {0: "batch"},
            "embeddings": {0: "batch"},
        },
        dynamo=False,
    )
    model_proto = onnx.load(str(output_path), load_external_data=True)
    onnx.checker.check_model(model_proto)
    # Guarantee weights are embedded in the single .onnx file (no sidecar)
    onnx.save_model(model_proto, str(output_path), save_as_external_data=False)
    if data_sidecar.exists():
        data_sidecar.unlink()


def export_all(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    onnx_dir = project_root / "models" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # 1. Image EfficientNet-B0
    img_dir = project_root / "models" / "trained" / "image_baseline"
    img_map = json.loads((img_dir / "class_mapping.json").read_text(encoding="utf-8"))
    img_ckpt = torch.load(img_dir / "best_model.pt", map_location="cpu", weights_only=False)
    img_mcfg = img_ckpt.get("model_config") or {}
    img_model = EfficientNetB0Classifier(
        num_classes=int(img_map["num_classes"]),
        dropout_rate=float(img_mcfg.get("dropout_rate", 0.3)),
        pretrained=False,
    )
    img_model.load_state_dict(img_ckpt["model_state_dict"])
    img_model.eval()
    for p in img_model.parameters():
        p.requires_grad_(False)

    img_onnx_path = onnx_dir / "image_model.onnx"
    _export_single_file(
        _ImageOnnxWrapper(img_model),
        torch.zeros((1, 3, 224, 224), dtype=torch.float32),
        img_onnx_path,
        input_name="image",
    )

    # 2. Audio EfficientNet-B0 segment encoder (MIL aggregation runs in exact NumPy)
    aud_dir = project_root / "models" / "trained" / "audio_baseline"
    aud_map = json.loads((aud_dir / "class_mapping.json").read_text(encoding="utf-8"))
    aud_ckpt = torch.load(aud_dir / "best_model.pt", map_location="cpu", weights_only=False)
    aud_mcfg = aud_ckpt.get("model_config") or {}
    mil_pooling = str(aud_mcfg.get("mil_pooling", "topk_mean"))
    topk_fraction = float(aud_mcfg.get("topk_fraction", 0.5))
    aud_model = EfficientNetB0AudioMIL(
        num_classes=int(aud_map["num_classes"]),
        dropout_rate=float(aud_mcfg.get("dropout_rate", 0.3)),
        pretrained=False,
        mil_pooling=mil_pooling,
        topk_fraction=topk_fraction,
    )
    aud_model.load_state_dict(aud_ckpt["model_state_dict"])
    aud_model.eval()
    for p in aud_model.parameters():
        p.requires_grad_(False)

    aud_onnx_path = onnx_dir / "audio_segment_model.onnx"
    _export_single_file(
        _AudioSegmentOnnxWrapper(aud_model),
        torch.zeros((1, 1, 128, 501), dtype=torch.float32),
        aud_onnx_path,
        input_name="segments",
    )

    onnx_meta = {
        "schema_version": "1.0.0",
        "opset_version": 17,
        "image_model": {
            "path": "models/onnx/image_model.onnx",
            "source_checkpoint": "models/trained/image_baseline/best_model.pt",
            "input_shape": ["batch", 3, 224, 224],
            "outputs": ["logits", "embeddings"],
            "size_bytes": img_onnx_path.stat().st_size,
            "sha256": _sha256(img_onnx_path),
        },
        "audio_model": {
            "path": "models/onnx/audio_segment_model.onnx",
            "source_checkpoint": "models/trained/audio_baseline/best_model.pt",
            "input_shape": ["segments", 1, 128, 501],
            "outputs": ["logits", "embeddings"],
            "mil_pooling": mil_pooling,
            "topk_fraction": topk_fraction,
            "size_bytes": aud_onnx_path.stat().st_size,
            "sha256": _sha256(aud_onnx_path),
        },
    }
    (onnx_dir / "onnx_metadata.json").write_text(json.dumps(onnx_meta, indent=2) + "\n", encoding="utf-8")

    # Build separate ONNX artifact manifest (14 artifacts: 2 ONNX + 12 shared configs/prototypes/stats/ecology + onnx_metadata)
    base_manifest = json.loads((project_root / "models" / "artifact_manifest.json").read_text(encoding="utf-8"))
    onnx_artifacts: list[dict[str, Any]] = []
    for item in base_manifest["artifacts"]:
        if item["path"] == "models/trained/image_baseline/best_model.pt":
            onnx_artifacts.append(
                {
                    "path": "models/onnx/image_model.onnx",
                    "role": "onnx_image_efficientnet_b0",
                    "required": True,
                    "size_bytes": onnx_meta["image_model"]["size_bytes"],
                    "sha256": onnx_meta["image_model"]["sha256"],
                }
            )
        elif item["path"] == "models/trained/audio_baseline/best_model.pt":
            onnx_artifacts.append(
                {
                    "path": "models/onnx/audio_segment_model.onnx",
                    "role": "onnx_audio_efficientnet_b0_segment_encoder",
                    "required": True,
                    "size_bytes": onnx_meta["audio_model"]["size_bytes"],
                    "sha256": onnx_meta["audio_model"]["sha256"],
                }
            )
        else:
            onnx_artifacts.append(item)

    meta_path = onnx_dir / "onnx_metadata.json"
    onnx_artifacts.append(
        {
            "path": "models/onnx/onnx_metadata.json",
            "role": "onnx_mil_pooling_metadata",
            "required": True,
            "size_bytes": meta_path.stat().st_size,
            "sha256": _sha256(meta_path),
        }
    )

    onnx_manifest = {
        "schema_version": "1.0.0",
        "generated_for": "ECHOES ONNX CPU Inference Runtime (Render Free Tier)",
        "total_artifacts": len(onnx_artifacts),
        "total_size_bytes": sum(int(a["size_bytes"]) for a in onnx_artifacts),
        "artifacts": onnx_artifacts,
    }
    manifest_out = project_root / "models" / "artifact_manifest_onnx.json"
    manifest_out.write_text(json.dumps(onnx_manifest, indent=2) + "\n", encoding="utf-8")
    return {"onnx_metadata": onnx_meta, "manifest_path": str(manifest_out)}


if __name__ == "__main__":
    print(json.dumps(export_all(), indent=2))
