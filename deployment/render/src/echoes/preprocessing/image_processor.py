"""Configurable EXIF-safe aspect-preserving image preprocessing and normalization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class ImagePreprocessConfig:
    """Baseline vision preprocessing config preserving bird anatomy."""

    target_width: int = 224
    target_height: int = 224
    resize_mode: str = "letterbox"  # "letterbox" preserves full bird features; "center_crop" optional
    pad_color_rgb: tuple[int, int, int] = (114, 114, 114)
    norm_preset: str = "imagenet"  # "imagenet" | "clip" | "custom_train"


def load_exif_rgb(path: Path) -> Image.Image:
    """Load an image read-only, apply EXIF orientation, and convert to RGB."""
    with Image.open(path) as im:
        oriented = ImageOps.exif_transpose(im)
        return oriented.convert("RGB")


def resize_aspect_preserving(
    img: Image.Image,
    target_size: tuple[int, int] = (224, 224),
    mode: str = "letterbox",
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> Image.Image:
    """Resize image preserving aspect ratio without distorting bird proportions."""
    tw, th = target_size
    iw, ih = img.size
    if iw <= 0 or ih <= 0:
        raise ValueError("Invalid non-positive image size")

    if mode == "letterbox":
        scale = min(tw / iw, th / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (tw, th), pad_color)
        offset = ((tw - nw) // 2, (th - nh) // 2)
        canvas.paste(resized, offset)
        return canvas

    if mode == "center_crop":
        scale = max(tw / iw, th / ih)
        nw = max(tw, int(round(iw * scale)))
        nh = max(th, int(round(ih * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - tw) // 2
        top = (nh - th) // 2
        return resized.crop((left, top, left + tw, top + th))

    raise ValueError(f"Unsupported resize_mode: {mode}")


def preprocess_image(
    path: Path,
    cfg: ImagePreprocessConfig,
    custom_mean: tuple[float, float, float] | None = None,
    custom_std: tuple[float, float, float] | None = None,
    return_pil: bool = False,
) -> tuple[np.ndarray, Image.Image | None]:
    """Produce normalized float32 tensor [3, H, W] from raw image without modifying disk file."""
    rgb = load_exif_rgb(path)
    processed_pil = resize_aspect_preserving(
        rgb,
        target_size=(cfg.target_width, cfg.target_height),
        mode=cfg.resize_mode,
        pad_color=cfg.pad_color_rgb,
    )
    arr = np.asarray(processed_pil, dtype=np.float32) / 255.0

    if cfg.norm_preset == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif cfg.norm_preset == "clip":
        mean, std = CLIP_MEAN, CLIP_STD
    elif cfg.norm_preset == "custom_train":
        mean = custom_mean or IMAGENET_MEAN
        std = custom_std or IMAGENET_STD
    else:
        raise ValueError(f"Unsupported norm_preset: {cfg.norm_preset}")

    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    norm_chw = np.transpose((arr - mean_arr) / std_arr, (2, 0, 1)).astype(np.float32)
    return norm_chw, (processed_pil if return_pil else None)


def fit_training_image_normalization_stats(
    image_train_df: pd.DataFrame,
    project_root: Path,
    cfg: ImagePreprocessConfig,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Compute exact per-channel RGB mean & std strictly from the image_train split."""
    import pandas as pd
    from tqdm import tqdm

    if image_train_df.empty:
        return {
            "config": asdict(cfg),
            "fit_split": "TRAIN_ONLY",
            "images_measured": 0,
            "train_channel_mean_rgb": list(IMAGENET_MEAN),
            "train_channel_std_rgb": list(IMAGENET_STD),
            "imagenet_mean_rgb": list(IMAGENET_MEAN),
            "imagenet_std_rgb": list(IMAGENET_STD),
        }

    # Verify strictly TRAIN-only rows
    non_train = image_train_df[image_train_df["split_status"] != "TRAIN"]
    if not non_train.empty:
        raise ValueError("Refusing to fit image normalization stats on non-TRAIN observations!")

    sum_rgb = np.zeros(3, dtype=np.float64)
    sq_sum_rgb = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    iterator = tqdm(
        image_train_df.itertuples(),
        total=len(image_train_df),
        desc="Image train stats",
        disable=not show_progress,
    )
    for rec in iterator:
        rgb = load_exif_rgb(project_root / str(rec.local_path))
        resized = resize_aspect_preserving(
            rgb,
            target_size=(cfg.target_width, cfg.target_height),
            mode=cfg.resize_mode,
            pad_color=cfg.pad_color_rgb,
        )
        arr = np.asarray(resized, dtype=np.float64) / 255.0
        flat = arr.reshape(-1, 3)
        sum_rgb += flat.sum(axis=0)
        sq_sum_rgb += np.square(flat).sum(axis=0)
        pixel_count += flat.shape[0]

    mean_rgb = sum_rgb / max(1, pixel_count)
    var_rgb = np.maximum(1e-12, (sq_sum_rgb / max(1, pixel_count)) - np.square(mean_rgb))
    std_rgb = np.sqrt(var_rgb)

    return {
        "config": asdict(cfg),
        "fit_split": "TRAIN_ONLY",
        "images_measured": int(len(image_train_df)),
        "train_channel_mean_rgb": [round(float(x), 6) for x in mean_rgb],
        "train_channel_std_rgb": [round(float(x), 6) for x in std_rgb],
        "imagenet_mean_rgb": list(IMAGENET_MEAN),
        "imagenet_std_rgb": list(IMAGENET_STD),
    }


class LazyPreprocessedImageDataset:
    """Memory-efficient lazy image loader ready for PyTorch Dataset wrapping in Phase 4."""

    def __init__(
        self,
        manifest_csv: Path,
        project_root: Path,
        cfg: ImagePreprocessConfig | None = None,
        label_to_idx: dict[str, int] | None = None,
    ) -> None:
        import pandas as pd

        self.df = pd.read_csv(manifest_csv, low_memory=False)
        self.project_root = Path(project_root)
        self.cfg = cfg or ImagePreprocessConfig()
        self.label_to_idx = label_to_idx or {}

    def __len__(self) -> int:
        return int(len(self.df))

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, dict[str, Any]]:
        row = self.df.iloc[index]
        tensor, _ = preprocess_image(self.project_root / str(row["local_path"]), self.cfg)
        sp = str(row.get("species_code") or "")
        label = self.label_to_idx.get(sp, -1)
        meta = {
            "observation_id": row["observation_id"],
            "species_code": sp,
            "split_status": row["split_status"],
            "quality_flags": row.get("quality_flags", ""),
        }
        return tensor, label, meta
