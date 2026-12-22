"""Extract penultimate 1280-D embeddings for TRAIN and VALIDATION splits and fit TRAIN-only PCA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch

from echoes.vision.dataset import EchoesImageDataset, create_image_dataloader
from echoes.vision.model import EfficientNetB0Classifier


def extract_train_val_embeddings(
    project_root: Path,
    model_dir: Path,
    embeddings_dir: Path | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Extract 1280-D embeddings strictly for image_train and image_validation splits."""
    model_dir = Path(model_dir)
    emb_dir = Path(embeddings_dir) if embeddings_dir is not None else (project_root / "datasets" / "processed" / "embeddings")
    emb_dir.mkdir(parents=True, exist_ok=True)

    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    species_to_idx = mapping["species_to_idx"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False)
    model = EfficientNetB0Classifier(
        num_classes=mapping["num_classes"],
        dropout_rate=float(ckpt.get("model_config", {}).get("dropout_rate", 0.3)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    results_info: dict[str, Any] = {}
    extracted: dict[str, np.ndarray] = {}
    extracted_dfs: dict[str, pd.DataFrame] = {}

    for split_name, manifest_name in (("TRAIN", "image_train.csv"), ("VALIDATION", "image_validation.csv")):
        manifest_path = project_root / "datasets" / "splits" / manifest_name
        ds = EchoesImageDataset(
            manifest_path,
            project_root=project_root,
            species_to_idx=species_to_idx,
            expected_split=split_name,
        )
        loader = create_image_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

        vecs: list[np.ndarray] = []
        obs_ids: list[str] = []
        with torch.inference_mode():
            for images, _, oids in loader:
                images = images.to(device, non_blocking=True)
                emb = model.extract_embeddings(images).cpu().numpy().astype(np.float32)
                vecs.append(emb)
                obs_ids.extend(list(oids))

        mat = np.vstack(vecs)
        out_key = "image_train" if split_name == "TRAIN" else "image_validation"
        npy_path = emb_dir / f"{out_key}.npy"
        np.save(npy_path, mat)

        idx_df = pd.DataFrame(
            {
                "row_index": np.arange(len(obs_ids)),
                "observation_id": obs_ids,
                "species_code": ds.df["species_code"].tolist(),
                "split_status": ds.df["split_status"].tolist(),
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

    # Fit 2D PCA strictly using training embeddings ONLY
    pca = PCA(n_components=2, random_state=42)
    train_pca = pca.fit_transform(extracted["image_train"])
    pca_df = extracted_dfs["image_train"].copy()
    pca_df["pc1"] = train_pca[:, 0]
    pca_df["pc2"] = train_pca[:, 1]
    pca_df.to_csv(emb_dir / "image_train_pca_2d.csv", index=False)

    meta = {
        "embedding_dim": int(extracted["image_train"].shape[1]),
        "best_epoch": int(ckpt.get("epoch", 0)),
        "excluded_splits": ["TEST", "UNFAMILIAR_TEST", "CAMERA_TRAP_EVALUATION", "QUARANTINE"],
        "pca_fit_split": "TRAIN_ONLY",
        "pca_explained_variance_ratio": [round(float(v), 5) for v in pca.explained_variance_ratio_],
        "splits": results_info,
    }
    (emb_dir / "image_embedding_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
