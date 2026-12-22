"""Phase 4A automated tests for PyTorch vision dataset, EfficientNet-B0 model, evaluation, embeddings, and isolation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.vision.dataset import (  # noqa: E402
    EchoesImageDataset,
    build_species_mapping,
    create_image_dataloader,
)
from echoes.vision.embeddings import extract_train_val_embeddings  # noqa: E402
from echoes.vision.evaluator import compute_expected_calibration_error, evaluate_image_validation  # noqa: E402
from echoes.vision.evidence import (  # noqa: E402
    GroupedTrainOutOfFoldPipeline,
    export_validation_evidence_for_analysis,
)
from echoes.vision.model import EfficientNetB0Classifier  # noqa: E402
from echoes.vision.trainer import ImageTrainingConfig, train_image_baseline  # noqa: E402


def _write_test_img(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((160, 240, 3), dtype=np.uint8)
    arr[:, :] = color
    arr[40:100, 60:160] = (230, 200, 40)
    Image.fromarray(arr).save(path)


def test_class_mapping_excludes_unfamiliar_and_is_deterministic(tmp_path: Path) -> None:
    sp_cfg = tmp_path / "species.yaml"
    sp_cfg.write_text(
        yaml.safe_dump(
            {
                "known_species_ids": ["zebra1", "alpha1"],
                "holdout_unfamiliar_species_ids": ["unfam1"],
                "species": [
                    {"primary_label": "zebra1", "common_name": "Zebra", "scientific_name": "Zebra sp"},
                    {"primary_label": "alpha1", "common_name": "Alpha", "scientific_name": "Alpha sp"},
                ],
            }
        ),
        encoding="utf-8",
    )
    m = build_species_mapping(sp_cfg, output_path=tmp_path / "class_mapping.json")
    assert m["num_classes"] == 2
    assert m["species_to_idx"] == {"alpha1": 0, "zebra1": 1}
    assert "unfam1" not in m["species_to_idx"]


def test_dataset_enforces_split_and_unfamiliar_isolation_and_shape(tmp_path: Path) -> None:
    _write_test_img(tmp_path / "a.jpg", (50, 100, 150))
    _write_test_img(tmp_path / "b.jpg", (120, 60, 40))

    sp_map = {"sp1": 0, "sp2": 1}
    df_ok = pd.DataFrame(
        [
            {"observation_id": "o1", "species_code": "sp1", "observation_role": "KNOWN", "split_status": "TRAIN", "local_path": "a.jpg"},
            {"observation_id": "o2", "species_code": "sp2", "observation_role": "KNOWN", "split_status": "TRAIN", "local_path": "b.jpg"},
        ]
    )
    ds = EchoesImageDataset(df_ok, tmp_path, sp_map, expected_split="TRAIN")
    loader = create_image_dataloader(ds, batch_size=2, shuffle=False, num_workers=0)
    imgs, labels, oids = next(iter(loader))
    assert imgs.shape == (2, 3, 224, 224)
    assert imgs.dtype == torch.float32
    assert labels.tolist() == [0, 1]
    assert list(oids) == ["o1", "o2"]

    # Reject TEST split, UNFAMILIAR species, and QUARANTINED roles
    with pytest.raises(ValueError):
        EchoesImageDataset(
            pd.DataFrame([{"observation_id": "o3", "species_code": "sp1", "observation_role": "KNOWN", "split_status": "TEST", "local_path": "a.jpg"}]),
            tmp_path,
            sp_map,
            expected_split="TRAIN",
        )
    with pytest.raises(ValueError):
        EchoesImageDataset(
            pd.DataFrame([{"observation_id": "o4", "species_code": "ashpri1", "observation_role": "UNFAMILIAR", "split_status": "TRAIN", "local_path": "a.jpg"}]),
            tmp_path,
            sp_map,
        )
    with pytest.raises(ValueError):
        EchoesImageDataset(
            pd.DataFrame([{"observation_id": "o5", "species_code": "sp1", "observation_role": "QUARANTINED", "split_status": "TRAIN", "local_path": "a.jpg"}]),
            tmp_path,
            sp_map,
        )


def test_efficientnet_b0_output_shapes_probabilities_and_freezing() -> None:
    model = EfficientNetB0Classifier(num_classes=10, dropout_rate=0.2, pretrained=False)
    model.freeze_backbone()
    counts_s1 = model.parameter_counts()
    assert counts_s1["trainable_parameters"] == 12810  # 1280*10 + 10

    unfrozen = model.unfreeze_last_blocks(3)
    assert len(unfrozen) == 3
    counts_s2 = model.parameter_counts()
    assert counts_s2["trainable_parameters"] > counts_s1["trainable_parameters"]

    x = torch.randn(3, 3, 224, 224)
    logits, emb = model.forward_with_embeddings(x)
    assert logits.shape == (3, 10)
    assert emb.shape == (3, 1280)
    probs = model.predict_probabilities(x)
    assert probs.shape == (3, 10)
    assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)


def test_training_checkpoint_evaluation_embeddings_and_evidence_pipeline(tmp_path: Path) -> None:
    sp_cfg = tmp_path / "species.yaml"
    sp_cfg.write_text(
        yaml.safe_dump(
            {
                "known_species_ids": ["sp1", "sp2"],
                "holdout_unfamiliar_species_ids": ["ashpri1"],
                "species": [
                    {"primary_label": "sp1", "common_name": "Bird One", "scientific_name": "Avis one"},
                    {"primary_label": "sp2", "common_name": "Bird Two", "scientific_name": "Avis two"},
                ],
            }
        ),
        encoding="utf-8",
    )

    tr_rows, va_rows = [], []
    for i in range(6):
        sp = "sp1" if i % 2 == 0 else "sp2"
        p = tmp_path / f"tr_{i}.jpg"
        _write_test_img(p, (200, 30, 30) if sp == "sp1" else (30, 30, 200))
        tr_rows.append(
            {
                "observation_id": f"tr_{i}",
                "species_code": sp,
                "observation_role": "KNOWN",
                "split_status": "TRAIN",
                "split_group_id": f"grp_tr_{i}",
                "local_path": f"tr_{i}.jpg",
                "quality_flags": "CLEAN",
            }
        )
    for i in range(4):
        sp = "sp1" if i % 2 == 0 else "sp2"
        p = tmp_path / f"va_{i}.jpg"
        _write_test_img(p, (200, 30, 30) if sp == "sp1" else (30, 30, 200))
        va_rows.append(
            {
                "observation_id": f"va_{i}",
                "species_code": sp,
                "observation_role": "KNOWN",
                "split_status": "VALIDATION",
                "split_group_id": f"grp_va_{i}",
                "local_path": f"va_{i}.jpg",
                "quality_flags": "CLEAN" if i < 2 else "BLURRY_LAPLACIAN_LT_100",
            }
        )

    splits_dir = tmp_path / "datasets" / "splits"
    splits_dir.mkdir(parents=True)
    tr_csv = splits_dir / "image_train.csv"
    va_csv = splits_dir / "image_validation.csv"
    pd.DataFrame(tr_rows).to_csv(tr_csv, index=False)
    pd.DataFrame(va_rows).to_csv(va_csv, index=False)

    model_dir = tmp_path / "models" / "trained" / "image_baseline"
    cfg = ImageTrainingConfig(
        batch_size=2,
        stage1_epochs=1,
        max_total_epochs=2,
        early_stopping_patience=2,
        mixed_precision=False,
    )
    summary = train_image_baseline(
        project_root=tmp_path,
        output_dir=model_dir,
        train_manifest=tr_csv,
        val_manifest=va_csv,
        species_config_path=sp_cfg,
        cfg=cfg,
        pretrained=False,
    )
    assert summary["completed_epochs"] == 2
    assert (model_dir / "best_model.pt").is_file()
    assert (model_dir / "last_checkpoint.pt").is_file()

    # Evaluation + evidence export + grouped OOF plan
    reports_dir = tmp_path / "reports"
    metrics = evaluate_image_validation(
        project_root=tmp_path,
        model_dir=model_dir,
        val_manifest=va_csv,
        reports_dir=reports_dir,
        batch_size=2,
    )
    assert "macro_f1" in metrics and "expected_calibration_error" in metrics
    ev_n = export_validation_evidence_for_analysis(
        reports_dir / "image_validation_predictions.csv",
        reports_dir / "val_evidence.jsonl",
    )
    assert ev_n == 4
    first_ev = json.loads((reports_dir / "val_evidence.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_ev["eligible_for_adaption_training"] is False

    oof = GroupedTrainOutOfFoldPipeline(tr_csv, n_splits=3)
    fold_df = oof.generate_fold_plan()
    assert oof.verify_zero_group_leakage(fold_df)

    # Embeddings extraction
    emb_meta = extract_train_val_embeddings(tmp_path, model_dir, batch_size=2)
    tr_emb = np.load(tmp_path / emb_meta["splits"]["image_train"]["npy_path"])
    va_emb = np.load(tmp_path / emb_meta["splits"]["image_validation"]["npy_path"])
    assert tr_emb.shape == (6, 1280)
    assert va_emb.shape == (4, 1280)


def test_calibration_ece_calculation() -> None:
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]])
    targets = np.array([0, 0, 1])
    ece, bins = compute_expected_calibration_error(probs, targets, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert sum(b["count"] for b in bins) == 3


def test_workspace_phase4a_artifacts_when_present() -> None:
    model_dir = PROJECT_ROOT / "models" / "trained" / "image_baseline"
    metrics_path = model_dir / "validation_metrics.json"
    if not metrics_path.is_file():
        pytest.skip("Phase 4A training has not run yet in workspace")

    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    assert mapping["num_classes"] == 10
    assert not (set(mapping["species_to_idx"]) & {"ashpri1", "grejun2", "mawthr1", "whcbar1"})

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["evaluation_split"] == "VALIDATION_ONLY"
    assert metrics["sample_count"] == 231

    emb_dir = PROJECT_ROOT / "datasets" / "processed" / "embeddings"
    assert (emb_dir / "image_train.npy").is_file()
    assert (emb_dir / "image_validation.npy").is_file()
    assert np.load(emb_dir / "image_train.npy").shape == (1042, 1280)
    assert np.load(emb_dir / "image_validation.npy").shape == (231, 1280)
