"""Extract recording-level 1280-D audio embeddings for TRAIN and VALIDATION splits only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch

from echoes.audio.dataset import (
    EchoesAudioBagDataset,
    create_audio_dataloader,
    load_audio_normalization_stats,
)
from echoes.audio.model import EfficientNetB0AudioMIL


def extract_audio_train_val_embeddings(
    project_root: Path,
    model_dir: Path,
    embeddings_dir: Path | None = None,
    norm_stats_path: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract 1280-D recording embeddings strictly for audio_train and audio_validation."""
    model_dir = Path(model_dir)
    emb_dir = Path(embeddings_dir) if embeddings_dir is not None else (project_root / "datasets" / "processed" / "embeddings")
    emb_dir.mkdir(parents=True, exist_ok=True)

    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    species_to_idx = mapping["species_to_idx"]
    norm_path = norm_stats_path or (project_root / "datasets" / "processed" / "audio_normalization_stats.json")
    norm_mean, norm_std, prep_cfg = load_audio_normalization_stats(norm_path)
    mel_cache = cache_dir if cache_dir is not None else (project_root / "datasets" / "interim" / "audio_mel_cache")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False)
    mcfg = ckpt.get("model_config") or {}

    model = EfficientNetB0AudioMIL(
        num_classes=mapping["num_classes"],
        dropout_rate=float(mcfg.get("dropout_rate", 0.3)),
        pretrained=False,
        mil_pooling=str(mcfg.get("mil_pooling", "topk_mean")),
        topk_fraction=float(mcfg.get("topk_fraction", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    seg_csv = project_root / "datasets" / "splits" / "audio_segments_manifest.csv"
    results_info: dict[str, Any] = {}
    extracted: dict[str, np.ndarray] = {}
    extracted_dfs: dict[str, pd.DataFrame] = {}

    for split_name, manifest_name in (("TRAIN", "audio_train.csv"), ("VALIDATION", "audio_validation.csv")):
        manifest_path = project_root / "datasets" / "splits" / manifest_name
        ds = EchoesAudioBagDataset(
            recording_manifest_or_df=manifest_path,
            segments_manifest_or_df=seg_csv if seg_csv.is_file() else None,
            project_root=project_root,
            species_to_idx=species_to_idx,
            norm_mean=norm_mean,
            norm_std=norm_std,
            preprocess_cfg=prep_cfg,
            expected_split=split_name,
            max_segments_per_bag=None,
            training_mode=False,
            cache_dir=mel_cache,
        )
        loader = create_audio_dataloader(ds, batch_size=1, shuffle=False, num_workers=0)

        vecs: list[np.ndarray] = []
        obs_ids: list[str] = []
        with torch.inference_mode():
            for batch in loader:
                bags = batch["bags"].to(device, non_blocking=True)
                bag_mask = batch["bag_mask"].to(device, non_blocking=True)
                _, _, rec_emb = model.predict_recording_probabilities(bags, bag_mask=bag_mask)
                vecs.append(rec_emb.cpu().numpy().astype(np.float32))
                obs_ids.extend(batch["observation_ids"])

        mat = np.vstack(vecs)
        out_key = "audio_train" if split_name == "TRAIN" else "audio_validation"
        npy_path = emb_dir / f"{out_key}.npy"
        np.save(npy_path, mat)

        idx_df = pd.DataFrame(
            {
                "row_index": np.arange(len(obs_ids)),
                "observation_id": obs_ids,
                "species_code": ds.rec_df["species_code"].tolist(),
                "split_status": ds.rec_df["split_status"].tolist(),
            }
        )
        idx_df.to_csv(emb_dir / f"{out_key}_index.csv", index=False)

        extracted[out_key] = mat
        extracted_dfs[out_key] = idx_df
        results_info[out_key] = {
            "shape": list(mat.shape),
            "dtype": str(mat.dtype),
            "npy_path": npy_path.relative_to(project_root).as_posix(),
            "index_path": (emb_dir / f"{out_key}_index.csv").relative_to(project_root).as_posix(),
        }

    # Fit 2D PCA strictly using training audio embeddings ONLY (never mixed with image embeddings)
    pca = PCA(n_components=2, random_state=42)
    train_pca = pca.fit_transform(extracted["audio_train"])
    pca_df = extracted_dfs["audio_train"].copy()
    pca_df["pc1"] = train_pca[:, 0]
    pca_df["pc2"] = train_pca[:, 1]
    pca_df.to_csv(emb_dir / "audio_train_pca_2d.csv", index=False)

    meta = {
        "embedding_dim": int(extracted["audio_train"].shape[1]),
        "modality": "audio_only",
        "best_epoch": int(ckpt.get("epoch", 0)),
        "excluded_splits": ["TEST", "UNFAMILIAR_TEST", "SOUNDSCAPE_EVALUATION", "QUARANTINE"],
        "pca_fit_split": "TRAIN_ONLY",
        "pca_explained_variance_ratio": [round(float(v), 5) for v in pca.explained_variance_ratio_],
        "splits": results_info,
    }
    (emb_dir / "audio_embedding_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
