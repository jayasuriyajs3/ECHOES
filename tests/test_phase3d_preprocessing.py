"""Phase 3D automated tests for quality assessment, deduplication, splitting, preprocessing, and leakage isolation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.preprocessing.audio_processor import (  # noqa: E402
    AudioPreprocessConfig,
    compute_log_mel_spectrogram,
    segment_waveform,
)
from echoes.preprocessing.deduplication import detect_duplicates_and_conflicts  # noqa: E402
from echoes.preprocessing.image_processor import (  # noqa: E402
    ImagePreprocessConfig,
    fit_training_image_normalization_stats,
    preprocess_image,
)
from echoes.preprocessing.quality import assess_audio_file, assess_image_file  # noqa: E402
from echoes.preprocessing.splitter import build_phase3d_splits  # noqa: E402


def _make_wav(path: Path, freq: float = 880.0, dur: float = 3.0, sr: int = 32000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2 * np.pi * freq * t)
    sf.write(str(path), wave, sr)


def _make_jpg(path: Path, w: int = 320, h: int = 200, color: tuple[int, int, int] = (80, 140, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    arr[40:120, 80:200] = (200, 180, 50)
    Image.fromarray(arr).save(path)


def test_audio_and_image_quality_metrics_and_corruption_flags(tmp_path: Path) -> None:
    wav_ok = tmp_path / "ok.wav"
    _make_wav(wav_ok, dur=3.0)
    res_ok = assess_audio_file(wav_ok, compute_checksum=True)
    assert res_ok["decoding_status"] == "OK"
    assert res_ok["duration_sec"] == pytest.approx(3.0, abs=0.01)
    assert "SHORT_DURATION_LT_5S" in res_ok["quality_flags"]
    assert len(res_ok["sha256"]) == 64

    wav_bad = tmp_path / "corrupt.wav"
    wav_bad.write_bytes(b"not valid audio")
    res_bad = assess_audio_file(wav_bad)
    assert res_bad["decoding_status"] != "OK"
    assert "IS_CORRUPTED" in res_bad["quality_flags"]

    jpg_ok = tmp_path / "bird.jpg"
    _make_jpg(jpg_ok)
    img_res = assess_image_file(jpg_ok, compute_checksum=True)
    assert img_res["decoding_status"] == "OK"
    assert img_res["width"] == 320 and img_res["height"] == 200
    assert img_res["blur_laplacian_var"] >= 0.0
    assert len(img_res["phash"]) == 16


def test_duplicate_detection_and_primary_label_conflict_isolation(tmp_path: Path) -> None:
    aud_qa = pd.DataFrame(
        [
            {
                "observation_id": "aud_sp1_XC999",
                "dataset_source": "BirdCLEF-2024",
                "dataset_purpose": "SPECIES_RECOGNITION",
                "observation_role": "KNOWN",
                "species_code": "sp1",
                "secondary_labels": "",
                "recording_url": "https://xeno-canto.org/999",
                "source_identifier": "XC999",
                "contributor": "Alice",
                "sha256": "1" * 64,
                "duration_sec": 12.0,
                "rms_energy": 0.05,
                "decoding_status": "OK",
                "acoustic_fingerprint_json": json.dumps([1.0] + [0.0] * 15),
            },
            {
                "observation_id": "aud_sp2_XC999",
                "dataset_source": "BirdCLEF-2024",
                "dataset_purpose": "SPECIES_RECOGNITION",
                "observation_role": "KNOWN",
                "species_code": "sp2",
                "secondary_labels": "",
                "recording_url": "https://www.xeno-canto.org/999",
                "source_identifier": "XC999",
                "contributor": "Alice",
                "sha256": "2" * 64,
                "duration_sec": 12.0,
                "rms_energy": 0.05,
                "decoding_status": "OK",
                "acoustic_fingerprint_json": json.dumps([1.0] + [0.0] * 15),
            },
        ]
    )
    img_qa = pd.DataFrame(
        [
            {
                "observation_id": "img_sp1_1_1",
                "dataset_source": "iNaturalist",
                "dataset_purpose": "SPECIES_RECOGNITION",
                "observation_role": "KNOWN",
                "species_code": "sp1",
                "source_identifier": "1",
                "contributor": "Bob",
                "contributor_id": "10",
                "observation_url": "https://www.inaturalist.org/observations/1",
                "sha256": "a" * 64,
                "phash": "ffffffffffffffff",
            },
            {
                "observation_id": "img_sp1_2_2",
                "dataset_source": "iNaturalist",
                "dataset_purpose": "SPECIES_RECOGNITION",
                "observation_role": "KNOWN",
                "species_code": "sp1",
                "source_identifier": "2",
                "contributor": "Carol",
                "contributor_id": "20",
                "observation_url": "https://www.inaturalist.org/observations/2",
                "sha256": "b" * 64,
                "phash": "fffffffffffffffe",
            },
        ]
    )
    dup_df, conf_df, per_obs = detect_duplicates_and_conflicts(aud_qa, img_qa)
    assert len(dup_df) >= 2
    assert not conf_df.empty
    assert per_obs["aud_sp1_XC999"]["has_label_conflict"] is True
    assert per_obs["aud_sp2_XC999"]["has_label_conflict"] is True
    assert per_obs["img_sp1_1_1"]["duplicate_group_id"] == per_obs["img_sp1_2_2"]["duplicate_group_id"]


def test_reproducible_grouped_splitting_unfamiliar_quarantine_and_noise_folds() -> None:
    species_cfg = {"known_species_ids": ["sp1", "sp2"], "holdout_unfamiliar_species_ids": ["unfam1"]}
    reg_rows = []
    aud_qa_rows = []
    img_qa_rows = []

    # 10 contributors across sp1 and sp2 for audio and image
    for c_idx in range(10):
        sp = "sp1" if c_idx % 2 == 0 else "sp2"
        # Audio
        oid = f"aud_{sp}_XC{100 + c_idx}"
        reg_rows.append(
            {
                "observation_id": oid,
                "dataset_source": "BirdCLEF-2024",
                "dataset_purpose": "SPECIES_RECOGNITION",
                "modality": "audio",
                "species_code": sp,
                "observation_role": "KNOWN",
                "training_eligible": True,
                "evaluation_eligible": True,
                "augmentation_eligible": False,
                "contributor": f"Contrib_{c_idx}",
                "source_identifier": f"XC{100 + c_idx}",
                "original_filename": f"{sp}/XC{100 + c_idx}.ogg",
                "local_path": f"aud/{oid}.ogg",
                "quarantine_reason": None,
                "split_status": "UNASSIGNED",
            }
        )
        aud_qa_rows.append({"observation_id": oid, "decoding_status": "OK", "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"})
        # Image
        iid = f"img_{sp}_{1000 + c_idx}_1"
        reg_rows.append(
            {
                "observation_id": iid,
                "dataset_source": "iNaturalist",
                "dataset_purpose": "SPECIES_RECOGNITION",
                "modality": "image",
                "species_code": sp,
                "observation_role": "KNOWN",
                "training_eligible": True,
                "evaluation_eligible": True,
                "augmentation_eligible": False,
                "contributor": f"Photog_{c_idx}",
                "source_identifier": str(1000 + c_idx),
                "original_filename": f"{iid}.jpg",
                "local_path": f"img/{iid}.jpg",
                "quarantine_reason": None,
                "split_status": "UNASSIGNED",
            }
        )
        img_qa_rows.append({"observation_id": iid, "decoding_status": "OK", "contributor_id": str(c_idx), "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"})

    # Add quarantined, conflicting, unfamiliar, and ESC-50 fold 1/4/5 rows
    reg_rows.extend(
        [
            {"observation_id": "aud_sp1_XC503389", "dataset_source": "BirdCLEF-2024", "dataset_purpose": "SPECIES_RECOGNITION", "modality": "audio", "species_code": "sp1", "observation_role": "KNOWN", "training_eligible": True, "evaluation_eligible": True, "augmentation_eligible": False, "contributor": "Bjorn", "source_identifier": "XC503389", "original_filename": "sp1/XC503389.ogg", "local_path": "a1.ogg", "quarantine_reason": None, "split_status": "UNASSIGNED"},
            {"observation_id": "aud_sp2_XC503389", "dataset_source": "BirdCLEF-2024", "dataset_purpose": "SPECIES_RECOGNITION", "modality": "audio", "species_code": "sp2", "observation_role": "KNOWN", "training_eligible": True, "evaluation_eligible": True, "augmentation_eligible": False, "contributor": "Bjorn", "source_identifier": "XC503389", "original_filename": "sp2/XC503389.ogg", "local_path": "a2.ogg", "quarantine_reason": None, "split_status": "UNASSIGNED"},
            {"observation_id": "aud_sp1_XCQ", "dataset_source": "BirdCLEF-2024", "dataset_purpose": "QUARANTINE", "modality": "audio", "species_code": "sp1", "observation_role": "QUARANTINED", "training_eligible": False, "evaluation_eligible": False, "augmentation_eligible": False, "contributor": "QAuth", "source_identifier": "XCQ", "original_filename": "sp1/XCQ.ogg", "local_path": "aq.ogg", "quarantine_reason": "secondary_label_unfamiliar_overlap:unfam1", "split_status": "UNASSIGNED"},
            {"observation_id": "aud_unfam1_XCU", "dataset_source": "BirdCLEF-2024", "dataset_purpose": "UNFAMILIAR_EVALUATION", "modality": "audio", "species_code": "unfam1", "observation_role": "UNFAMILIAR", "training_eligible": False, "evaluation_eligible": True, "augmentation_eligible": False, "contributor": "UAuth", "source_identifier": "XCU", "original_filename": "unfam1/XCU.ogg", "local_path": "au.ogg", "quarantine_reason": None, "split_status": "UNASSIGNED"},
            {"observation_id": "esc_f1", "dataset_source": "ESC-50", "dataset_purpose": "NOISE_AUGMENTATION", "modality": "audio", "species_code": None, "observation_role": "NATURAL_ENVIRONMENTAL", "training_eligible": True, "evaluation_eligible": True, "augmentation_eligible": True, "contributor": None, "source_identifier": "1", "original_filename": "1-1.wav", "local_path": "e1.wav", "quarantine_reason": None, "split_status": "UNASSIGNED"},
            {"observation_id": "esc_f4", "dataset_source": "ESC-50", "dataset_purpose": "NOISE_AUGMENTATION", "modality": "audio", "species_code": None, "observation_role": "NATURAL_ENVIRONMENTAL", "training_eligible": True, "evaluation_eligible": True, "augmentation_eligible": True, "contributor": None, "source_identifier": "4", "original_filename": "4-1.wav", "local_path": "e4.wav", "quarantine_reason": None, "split_status": "UNASSIGNED"},
            {"observation_id": "esc_f5", "dataset_source": "ESC-50", "dataset_purpose": "NOISE_AUGMENTATION", "modality": "audio", "species_code": None, "observation_role": "NATURAL_ENVIRONMENTAL", "training_eligible": True, "evaluation_eligible": True, "augmentation_eligible": True, "contributor": None, "source_identifier": "5", "original_filename": "5-1.wav", "local_path": "e5.wav", "quarantine_reason": None, "split_status": "UNASSIGNED"},
        ]
    )
    aud_qa_rows.extend(
        [
            {"observation_id": "aud_sp1_XC503389", "decoding_status": "OK", "duplicate_group_id": "dup_xc503389", "has_label_conflict": True, "label_conflict_reasons": "PRIMARY_LABEL_CONFLICT", "quality_flags": "CLEAN"},
            {"observation_id": "aud_sp2_XC503389", "decoding_status": "OK", "duplicate_group_id": "dup_xc503389", "has_label_conflict": True, "label_conflict_reasons": "PRIMARY_LABEL_CONFLICT", "quality_flags": "CLEAN"},
            {"observation_id": "aud_sp1_XCQ", "decoding_status": "OK", "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"},
            {"observation_id": "aud_unfam1_XCU", "decoding_status": "OK", "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"},
            {"observation_id": "esc_f1", "decoding_status": "OK", "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"},
            {"observation_id": "esc_f4", "decoding_status": "OK", "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"},
            {"observation_id": "esc_f5", "decoding_status": "OK", "duplicate_group_id": "", "has_label_conflict": False, "label_conflict_reasons": "", "quality_flags": "CLEAN"},
        ]
    )
    esc_df = pd.DataFrame([{"filename": "1-1.wav", "fold": 1}, {"filename": "4-1.wav", "fold": 4}, {"filename": "5-1.wav", "fold": 5}])

    s1, _, sum1 = build_phase3d_splits(pd.DataFrame(reg_rows), pd.DataFrame(aud_qa_rows), pd.DataFrame(img_qa_rows), esc_df, species_cfg, seed=42)
    s2, _, _ = build_phase3d_splits(pd.DataFrame(reg_rows), pd.DataFrame(aud_qa_rows), pd.DataFrame(img_qa_rows), esc_df, species_cfg, seed=42)

    # Reproducibility check
    assert list(s1["audio_train"]["observation_id"]) == list(s2["audio_train"]["observation_id"])
    assert sum1["leakage_audit"]["audio_contributor_overlap_across_splits"] == 0
    assert sum1["leakage_audit"]["image_contributor_overlap_across_splits"] == 0
    assert sum1["leakage_audit"]["unfamiliar_in_known_splits"] == 0
    assert len(s1["quarantine"]) == 3
    assert set(s1["unfamiliar_audio_test"]["species_code"]) == {"unfam1"}
    assert list(s1["noise_train"]["original_filename"]) == ["1-1.wav"]
    assert list(s1["noise_validation"]["original_filename"]) == ["4-1.wav"]
    assert list(s1["noise_test"]["original_filename"]) == ["5-1.wav"]


def test_audio_segmentation_spectrogram_and_image_train_only_norm(tmp_path: Path) -> None:
    cfg_a = AudioPreprocessConfig(sample_rate_hz=32000, segment_duration_sec=5.0)
    # Short 2s wave -> padded cleanly to 5s
    wave_short = np.ones(32000 * 2, dtype=np.float32) * 0.1
    segs = segment_waveform(wave_short, cfg_a)
    assert len(segs) == 1
    assert segs[0]["padded_sec"] == pytest.approx(3.0, abs=0.01)
    mel = compute_log_mel_spectrogram(segs[0]["waveform"], cfg_a)
    assert mel.shape[0] == 128

    # Image preprocessing & TRAIN-only stat guard
    jpg1 = tmp_path / "t.jpg"
    _make_jpg(jpg1, w=400, h=200)
    cfg_i = ImagePreprocessConfig(target_width=224, target_height=224, resize_mode="letterbox")
    arr, pil_out = preprocess_image(jpg1, cfg_i, return_pil=True)
    assert arr.shape == (3, 224, 224)
    assert pil_out is not None and pil_out.size == (224, 224)

    bad_df = pd.DataFrame([{"local_path": "t.jpg", "split_status": "TEST"}])
    with pytest.raises(ValueError):
        fit_training_image_normalization_stats(bad_df, tmp_path, cfg_i, show_progress=False)


def test_workspace_phase3d_outputs_leakage_and_adaption_isolation() -> None:
    splits_dir = PROJECT_ROOT / "datasets" / "splits"
    summary_path = splits_dir / "split_summary.json"
    if not summary_path.is_file():
        pytest.skip("Phase 3D splits not generated in workspace yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    audit = summary["leakage_audit"]
    assert summary["unassigned_remaining"] == 0
    assert audit["audio_group_overlap_across_splits"] == 0
    assert audit["audio_contributor_overlap_across_splits"] == 0
    assert audit["audio_source_id_overlap_across_splits"] == 0
    assert audit["image_group_overlap_across_splits"] == 0
    assert audit["image_contributor_overlap_across_splits"] == 0
    assert audit["image_source_id_overlap_across_splits"] == 0
    assert audit["noise_source_group_overlap_across_splits"] == 0
    assert audit["unfamiliar_in_known_splits"] == 0
    assert audit["quarantined_in_known_splits"] == 0

    # Verify XC503389 and quarantined recordings are strictly inside quarantine.csv
    q_df = pd.read_csv(splits_dir / "quarantine.csv", low_memory=False)
    assert "XC503389" in set(q_df["source_identifier"].astype(str))
    assert len(q_df) >= 7  # 5 secondary unfamiliar + 2 XC503389

    # Verify Adaption training metadata contains strictly TRAIN known species
    adapt_csv = PROJECT_ROOT / "datasets" / "adaption" / "input" / "training_metadata.csv"
    assert adapt_csv.is_file()
    adf = pd.read_csv(adapt_csv, low_memory=False)
    assert (adf["split_status"] == "TRAIN").all()
    assert not adf["species_code"].isin({"ashpri1", "grejun2", "mawthr1", "whcbar1"}).any()
    assert not adf["observation_id"].isin(set(q_df["observation_id"])).any()

    # Verify segments inherit parent split cleanly
    seg_csv = splits_dir / "audio_segments_manifest.csv"
    assert seg_csv.is_file()
    seg_df = pd.read_csv(seg_csv, low_memory=False)
    assert set(seg_df["dataset_split"]).issubset({"TRAIN", "VALIDATION", "TEST", "UNFAMILIAR_TEST"})
