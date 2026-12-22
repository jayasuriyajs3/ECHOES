"""PyTorch image dataset and Windows-safe DataLoader utilities for ECHOES Phase 4A."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

from echoes.preprocessing.image_processor import ImagePreprocessConfig, preprocess_image

ALLOWED_DEV_SPLITS = frozenset({"TRAIN", "VALIDATION"})


def set_global_seed(seed: int = 42) -> None:
    """Set reproducible seeds across Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_species_mapping(
    species_config_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Construct a deterministic 10-class mapping strictly from known_species_ids."""
    cfg = yaml.safe_load(species_config_path.read_text(encoding="utf-8"))
    known_ids = sorted(str(s) for s in (cfg.get("known_species_ids") or []))
    unfam_ids = set(str(s) for s in (cfg.get("holdout_unfamiliar_species_ids") or []))
    if not known_ids:
        raise ValueError(f"No known_species_ids found in {species_config_path}")
    if set(known_ids) & unfam_ids:
        raise ValueError("Overlap detected between known_species_ids and holdout_unfamiliar_species_ids")

    details_by_id = {
        str(sp["primary_label"]): sp for sp in (cfg.get("species") or [])
    }
    species_to_idx = {sp_code: idx for idx, sp_code in enumerate(known_ids)}
    idx_to_species = {str(idx): sp_code for idx, sp_code in enumerate(known_ids)}
    species_metadata = {
        sp_code: {
            "class_idx": idx,
            "common_name": details_by_id.get(sp_code, {}).get("common_name", ""),
            "scientific_name": details_by_id.get(sp_code, {}).get("scientific_name", ""),
            "role": "KNOWN",
        }
        for idx, sp_code in enumerate(known_ids)
    }

    mapping = {
        "num_classes": len(known_ids),
        "closed_set_known_only": True,
        "species_to_idx": species_to_idx,
        "idx_to_species": idx_to_species,
        "species_metadata": species_metadata,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


class EchoesImageDataset(Dataset):
    """Lazy-loading PyTorch Dataset reusing ECHOES EXIF-safe 224x224 letterbox preprocessing.

    Refuses quarantined, unfamiliar, or non-allowed split rows to prevent data leakage.
    """

    def __init__(
        self,
        manifest_or_df: Path | pd.DataFrame,
        project_root: Path,
        species_to_idx: dict[str, int],
        expected_split: str | None = None,
        allowed_splits: frozenset[str] = ALLOWED_DEV_SPLITS,
        preprocess_cfg: ImagePreprocessConfig | None = None,
    ) -> None:
        if isinstance(manifest_or_df, (str, Path)):
            df = pd.read_csv(manifest_or_df, low_memory=False)
        else:
            df = manifest_or_df.copy()

        if df.empty:
            raise ValueError("Image dataset manifest is empty")

        # Strict safety & leakage checks
        if "split_status" in df.columns:
            splits_present = set(df["split_status"].dropna().astype(str).unique())
            if expected_split is not None and splits_present != {expected_split}:
                raise ValueError(
                    f"Expected split_status={expected_split!r}, found {sorted(splits_present)}"
                )
            disallowed = splits_present - set(allowed_splits)
            if disallowed:
                raise ValueError(
                    f"Disallowed splits {sorted(disallowed)} in development dataset!"
                )

        if "observation_role" in df.columns:
            roles = set(df["observation_role"].dropna().astype(str).unique())
            if roles & {"QUARANTINED", "UNFAMILIAR"}:
                raise ValueError(f"Unlawful observation_role in training/val dataset: {sorted(roles)}")

        species_set = set(df["species_code"].dropna().astype(str).unique())
        unknown_to_map = species_set - set(species_to_idx.keys())
        if unknown_to_map:
            raise ValueError(
                f"Dataset contains unmapped/unfamiliar species codes: {sorted(unknown_to_map)}"
            )

        self.df = df.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.species_to_idx = dict(species_to_idx)
        self.cfg = preprocess_cfg or ImagePreprocessConfig(
            target_width=224,
            target_height=224,
            resize_mode="letterbox",
            norm_preset="imagenet",
        )

    def __len__(self) -> int:
        return int(len(self.df))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.df.iloc[index]
        img_path = self.project_root / str(row["local_path"])
        arr_chw, _ = preprocess_image(img_path, self.cfg)
        tensor = torch.from_numpy(arr_chw)  # float32 [3, 224, 224], ImageNet-normalized once
        label = int(self.species_to_idx[str(row["species_code"])])
        obs_id = str(row["observation_id"])
        return tensor, label, obs_id


def create_image_dataloader(
    dataset: EchoesImageDataset,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Create a reproducible, Windows-compatible DataLoader."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    generator = torch.Generator()
    generator.manual_seed(seed)

    def _seed_worker(worker_id: int) -> None:
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator if shuffle else None,
        drop_last=False,
    )
