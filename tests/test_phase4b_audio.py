"""Phase 4B automated tests for audio bag dataset, MIL aggregation, EfficientNet-B0 audio, and leakage isolation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.audio.dataset import (  # noqa: E402
    EchoesAudioBagDataset,
    create_audio_dataloader,
    verify_and_load_shared_class_mapping,
)
from echoes.audio.embeddings import extract_audio_train_val_embeddings  # noqa: E402
from echoes.audio.evaluator import evaluate_audio_validation  # noqa: E402
from echoes.audio.evidence import build_audio_train_oof_plan, export_audio_validation_evidence  # noqa: E402
from echoes.audio.model import EfficientNetB0AudioMIL  # noqa: E402
from echoes.audio.trainer import AudioTrainingConfig, train_audio_baseline  # noqa: E402
from echoes.preprocessing.audio_processor import AudioPreprocessConfig  # noqa: E402


def _write_test_audio(path: Path, freq: float = 1200.0, dur_sec: float = 10.0, sr: int = 32000, silent_tail: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(dur_sec * sr)
    t = np.linspace(0, dur_sec, n, endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2 * np.pi * freq * t)
    if silent_tail and n >= sr * 5:
        wave[sr * 5 :] = 0.0
    sf.write(str(path), wave, sr)


def _write_shared_mapping(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {
        "num_classes": 2,
        "closed_set_known_only": True,
        "species_to_idx": {"sp1": 0, "sp2": 1},
        "idx_to_species": {"0": "sp1", "1": "sp2"},
        "species_metadata": {
            "sp1": {"class_idx": 0, "common_name": "One", "scientific_name": "Avis one", "role": "KNOWN"},
            "sp2": {"class_idx": 1, "common_name": "Two", "scientific_name": "Avis two", "role": "KNOWN"},
        },
    }
    path.write_text(json.dumps(mapping), encoding="utf-8")
    return path


def test_audio_dataset_loading_spectrogram_dims_silent_and_split_isolation(tmp_path: Path) -> None:
    _write_test_audio(tmp_path / "rec1.wav", dur_sec=10.0, silent_tail=True)
    _write_test_audio(tmp_path / "rec2.wav", dur_sec=5.0, freq=2200.0)

    sp_map = {"sp1": 0, "sp2": 1}
    rec_df = pd.DataFrame(
        [
            {"observation_id": "rec1", "species_code": "sp1", "observation_role": "KNOWN", "split_status": "TRAIN", "local_path": "rec1.wav"},
            {"observation_id": "rec2", "species_code": "sp2", "observation_role": "KNOWN", "split_status": "TRAIN", "local_path": "rec2.wav"},
        ]
    )
    seg_df = pd.DataFrame(
        [
            {"parent_observation_id": "rec1", "dataset_split": "TRAIN", "start_time_sec": 0.0, "segment_rms": 0.15, "is_silent_segment": False},
            {"parent_observation_id": "rec1", "dataset_split": "TRAIN", "start_time_sec": 5.0, "segment_rms": 0.0, "is_silent_segment": True},
            {"parent_observation_id": "rec2", "dataset_split": "TRAIN", "start_time_sec": 0.0, "segment_rms": 0.15, "is_silent_segment": False},
        ]
    )

    ds = EchoesAudioBagDataset(
        rec_df,
        seg_df,
        project_root=tmp_path,
        species_to_idx=sp_map,
        norm_mean=-8.0,
        norm_std=1.5,
        expected_split="TRAIN",
        cache_dir=tmp_path / "cache",
    )
    assert ds.stats_summary["silent_segments_excluded"] == 1
    assert ds.stats_summary["usable_non_silent_segments"] == 2

    loader = create_audio_dataloader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    assert batch["bags"].shape == (2, 1, 1, 128, 501)
    assert batch["bag_mask"].shape == (2, 1)
    assert batch["bag_mask"].all()

    # Cross-split segment leakage rejected cleanly
    bad_seg = seg_df.copy()
    bad_seg.loc[0, "dataset_split"] = "TEST"
    with pytest.raises(ValueError):
        EchoesAudioBagDataset(rec_df, bad_seg, tmp_path, sp_map, -8.0, 1.5, expected_split="TRAIN")

    # Unfamiliar / quarantined recordings rejected cleanly
    with pytest.raises(ValueError):
        EchoesAudioBagDataset(
            pd.DataFrame([{"observation_id": "bad", "species_code": "ashpri1", "observation_role": "UNFAMILIAR", "split_status": "TRAIN", "local_path": "rec1.wav"}]),
            None,
            tmp_path,
            sp_map,
            -8.0,
            1.5,
        )


def test_audio_model_mil_aggregation_output_shapes_and_probabilities() -> None:
    model = EfficientNetB0AudioMIL(num_classes=10, dropout_rate=0.2, pretrained=False, mil_pooling="topk_mean", topk_fraction=0.5)
    bags = torch.randn(2, 4, 1, 128, 501)
    mask = torch.tensor([[True, True, True, True], [True, False, False, False]])

    rec_logits, rec_emb, seg_logits = model.forward_bag(bags, bag_mask=mask)
    assert rec_logits.shape == (2, 10)
    assert rec_emb.shape == (2, 1280)
    assert seg_logits.shape == (2, 4, 10)

    rec_probs, seg_probs, _ = model.predict_recording_probabilities(bags, bag_mask=mask)
    assert rec_probs.shape == (2, 10)
    assert torch.allclose(rec_probs.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(seg_probs.sum(dim=-1), torch.ones(2, 4), atol=1e-5)


def test_shared_class_mapping_consistency_with_image_baseline(tmp_path: Path) -> None:
    img_map_path = PROJECT_ROOT / "models" / "trained" / "image_baseline" / "class_mapping.json"
    if not img_map_path.is_file():
        pytest.skip("Image class_mapping.json not present")
    copied = verify_and_load_shared_class_mapping(img_map_path, tmp_path / "audio_map.json")
    orig = json.loads(img_map_path.read_text(encoding="utf-8"))
    assert copied["species_to_idx"] == orig["species_to_idx"]
    assert "ashpri1" not in copied["species_to_idx"]


def test_audio_training_checkpoint_evaluation_embeddings_and_evidence(tmp_path: Path) -> None:
    img_map = tmp_path / "img_class_mapping.json"
    _write_shared_mapping(img_map)
    # Override shared mapping check for 2-class unit fixture
    raw = json.loads(img_map.read_text(encoding="utf-8"))
    raw["num_classes"] = 10
    # Keep 2 classes test using monkeypatch? Instead cleanly create a 10-class minimal mapping or test trainer/evaluator directly:
    classes = [f"sp{i}" for i in range(10)]
    mapping_10 = {
        "num_classes": 10,
        "closed_set_known_only": True,
        "species_to_idx": {s: i for i, s in enumerate(classes)},
        "idx_to_species": {str(i): s for i, s in enumerate(classes)},
        "species_metadata": {s: {"class_idx": i, "common_name": s, "scientific_name": s, "role": "KNOWN"} for i, s in enumerate(classes)},
    }
    img_map.write_text(json.dumps(mapping_10), encoding="utf-8")

    norm_stats = tmp_path / "audio_norm.json"
    norm_stats.write_text(
        json.dumps(
            {
                "config": {
                    "mono": True,
                    "sample_rate_hz": 32000,
                    "segment_duration_sec": 5.0,
                    "segment_overlap_sec": 0.0,
                    "pad_short": True,
                    "amplitude_norm": "peak",
                    "target_rms": 0.05,
                    "n_fft": 1024,
                    "hop_length": 320,
                    "n_mels": 128,
                    "fmin_hz": 50.0,
                    "fmax_hz": 14000.0,
                    "silence_rms_threshold": 0.002,
                },
                "fit_split": "TRAIN_ONLY",
                "log_mel_mean": -8.0,
                "log_mel_std": 1.5,
            }
        ),
        encoding="utf-8",
    )

    tr_rows, va_rows, seg_rows = [], [], []
    for i in range(4):
        sp = "sp0" if i % 2 == 0 else "sp1"
        p = tmp_path / f"tr_{i}.wav"
        _write_test_audio(p, freq=800.0 if sp == "sp0" else 2400.0, dur_sec=6.0)
        oid = f"tr_{i}"
        tr_rows.append({"observation_id": oid, "species_code": sp, "observation_role": "KNOWN", "split_status": "TRAIN", "split_group_id": f"grp_{i}", "contributor": f"C{i}", "local_path": f"tr_{i}.wav", "duration_sec": 6.0, "quality_rating": 4.0, "quality_flags": "CLEAN"})
        seg_rows.append({"parent_observation_id": oid, "dataset_split": "TRAIN", "start_time_sec": 0.0, "segment_rms": 0.15, "is_silent_segment": False})
    for i in range(2):
        sp = "sp0" if i == 0 else "sp1"
        p = tmp_path / f"va_{i}.wav"
        _write_test_audio(p, freq=800.0 if sp == "sp0" else 2400.0, dur_sec=5.0)
        oid = f"va_{i}"
        va_rows.append({"observation_id": oid, "species_code": sp, "observation_role": "KNOWN", "split_status": "VALIDATION", "split_group_id": f"vgrp_{i}", "contributor": f"VC{i}", "local_path": f"va_{i}.wav", "duration_sec": 5.0, "quality_rating": 4.0, "quality_flags": "CLEAN", "source_identifier": f"XC{i}"})
        seg_rows.append({"parent_observation_id": oid, "dataset_split": "VALIDATION", "start_time_sec": 0.0, "segment_rms": 0.15, "is_silent_segment": False})

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    tr_csv = splits_dir / "audio_train.csv"
    va_csv = splits_dir / "audio_validation.csv"
    seg_csv = splits_dir / "audio_segments_manifest.csv"
    pd.DataFrame(tr_rows).to_csv(tr_csv, index=False)
    pd.DataFrame(va_rows).to_csv(va_csv, index=False)
    pd.DataFrame(seg_rows).to_csv(seg_csv, index=False)

    model_dir = tmp_path / "models" / "audio_baseline"
    cfg = AudioTrainingConfig(batch_size=2, train_segments_per_recording=2, stage1_epochs=1, max_total_epochs=2, early_stopping_patience=2, mixed_precision=False)
    summary = train_audio_baseline(
        project_root=tmp_path,
        output_dir=model_dir,
        image_mapping_path=img_map,
        train_manifest=tr_csv,
        val_manifest=va_csv,
        segments_manifest=seg_csv,
        norm_stats_path=norm_stats,
        cache_dir=tmp_path / "mel_cache",
        cfg=cfg,
        pretrained=False,
    )
    assert summary["completed_epochs"] == 2
    assert (model_dir / "best_model.pt").is_file()

    reports_dir = tmp_path / "reports"
    metrics = evaluate_audio_validation(
        project_root=tmp_path,
        model_dir=model_dir,
        val_manifest=va_csv,
        segments_manifest=seg_csv,
        norm_stats_path=norm_stats,
        reports_dir=reports_dir,
        cache_dir=tmp_path / "mel_cache",
    )
    assert metrics["recording_count"] == 2
    assert "macro_f1" in metrics and "expected_calibration_error" in metrics

    ev_n = export_audio_validation_evidence(reports_dir / "audio_validation_predictions.csv", reports_dir / "audio_ev.jsonl")
    assert ev_n == 2
    ev_row = json.loads((reports_dir / "audio_ev.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert ev_row["eligible_for_adaption_training"] is False

    oof_df = build_audio_train_oof_plan(tr_csv, splits_dir / "audio_oof.csv", n_splits=2)
    assert len(oof_df) == 4


def test_workspace_phase4b_artifacts_when_present() -> None:
    model_dir = PROJECT_ROOT / "models" / "trained" / "audio_baseline"
    metrics_path = model_dir / "validation_metrics.json"
    if not metrics_path.is_file():
        pytest.skip("Phase 4B audio training has not run yet in workspace")

    img_map = json.loads((PROJECT_ROOT / "models" / "trained" / "image_baseline" / "class_mapping.json").read_text(encoding="utf-8"))
    aud_map = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    assert aud_map["species_to_idx"] == img_map["species_to_idx"]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["evaluation_split"] == "VALIDATION_ONLY"
    assert metrics["recording_count"] == 239

    emb_dir = PROJECT_ROOT / "datasets" / "processed" / "embeddings"
    assert np.load(emb_dir / "audio_train.npy").shape == (1009, 1280)
    assert np.load(emb_dir / "audio_validation.npy").shape == (239, 1280)
