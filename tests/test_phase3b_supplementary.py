"""Phase 3B automated tests for ESC-50, soundscapes, camera traps, registry, and integrity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import soundfile as sf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from echoes.ingestion.camera_traps import (  # noqa: E402
    build_caltech_sampling_plan,
    validate_camera_trap_image,
)
from echoes.ingestion.esc50 import (  # noqa: E402
    build_esc50_manifest,
    categorize_esc50_sound,
    is_clean_non_bird_noise,
)
from echoes.ingestion.registry import build_unified_dataset_registry  # noqa: E402
from echoes.ingestion.soundscapes import (  # noqa: E402
    analyse_soundscape_metadata,
    compute_recording_temporal_overlap,
)
import verify_phase3b_integrity  # noqa: E402


def _write_wav(path: Path, sr: int = 44100, dur: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    sf.write(str(path), 0.1 * np.sin(2 * np.pi * 440 * t), sr)


def _write_jpg(path: Path, color: tuple[int, int, int] = (20, 20, 20)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), color=color).save(path, format="JPEG")


def test_esc50_category_mapping_and_biological_protection(tmp_path: Path) -> None:
    assert categorize_esc50_sound("rain") == "NATURAL_ENVIRONMENTAL"
    assert categorize_esc50_sound("chainsaw") == "ANTHROPOGENIC"
    assert categorize_esc50_sound("crickets") == "NON_TARGET_BIOLOGICAL"
    assert categorize_esc50_sound("chirping_birds") == "BIRD_RELATED"
    assert categorize_esc50_sound("toilet_flush") == "OTHER"

    assert is_clean_non_bird_noise("NATURAL_ENVIRONMENTAL") is True
    assert is_clean_non_bird_noise("ANTHROPOGENIC") is True
    assert is_clean_non_bird_noise("NON_TARGET_BIOLOGICAL") is False
    assert is_clean_non_bird_noise("BIRD_RELATED") is False
    assert is_clean_non_bird_noise("OTHER") is False

    esc_root = tmp_path / "esc50"
    (esc_root / "meta").mkdir(parents=True)
    _write_wav(esc_root / "audio" / "1-100-A-10.wav")
    _write_wav(esc_root / "audio" / "1-101-A-14.wav")
    _write_wav(esc_root / "audio" / "1-102-A-11.wav")
    pd.DataFrame(
        [
            {"filename": "1-100-A-10.wav", "fold": 1, "target": 10, "category": "rain", "esc10": True, "src_file": 100, "take": "A"},
            {"filename": "1-101-A-14.wav", "fold": 1, "target": 14, "category": "chirping_birds", "esc10": False, "src_file": 101, "take": "A"},
            {"filename": "1-102-A-11.wav", "fold": 2, "target": 11, "category": "insects", "esc10": False, "src_file": 102, "take": "A"},
        ]
    ).to_csv(esc_root / "meta" / "esc50.csv", index=False)

    manifest_df, summary = build_esc50_manifest(esc_root, tmp_path)
    assert summary["validated_audio_count"] == 3
    assert summary["clean_non_bird_augmentation_eligible"] == 1
    assert summary["bird_related_excluded_count"] == 1
    assert bool(manifest_df.loc[manifest_df["category"] == "chirping_birds", "noise_augmentation_eligible"].iloc[0]) is False
    assert bool(manifest_df.loc[manifest_df["category"] == "insects", "noise_augmentation_eligible"].iloc[0]) is False


def test_temporal_overlap_and_soundscape_annotation_parsing(tmp_path: Path) -> None:
    # Same file, two species, NON-overlapping in time -> has_temporal_overlap must be False
    non_ov = compute_recording_temporal_overlap([(1.0, 2.0, "spA"), (2.0, 3.0, "spB")])
    assert non_ov["has_temporal_overlap"] is False
    assert non_ov["overlapping_pair_count"] == 0

    # Same species overlapping itself -> NOT cross-species overlap
    same_sp = compute_recording_temporal_overlap([(1.0, 2.5, "spA"), (2.0, 3.0, "spA")])
    assert same_sp["has_temporal_overlap"] is False

    # Different species overlapping [2.0, 2.6] -> overlap duration 0.6
    cross_ov = compute_recording_temporal_overlap([(1.0, 2.6, "spA"), (2.0, 3.2, "spB")])
    assert cross_ov["has_temporal_overlap"] is True
    assert cross_ov["overlapping_species_pair_count"] == 1
    assert cross_ov["overlap_duration_sec"] == 0.6
    assert cross_ov["max_concurrent_species"] == 2

    # Metadata parsing + taxonomy matching by scientific name
    meta_dir = tmp_path / "ss_meta"
    meta_dir.mkdir()
    pd.DataFrame(
        [
            {"Species eBird Code": "alt_code", "Scientific Name": "Pycnonotus jocosus", "Common Name": "Red-whiskered Bulbul"},
            {"Species eBird Code": "mawthr1", "Scientific Name": "Myophonus horsfieldii", "Common Name": "Malabar Whistling-Thrush"},
        ]
    ).to_csv(meta_dir / "species.csv", index=False)
    pd.DataFrame(
        [
            {"Filename": "WGH_0001_001_20200101_060000.flac", "Start Time (s)": 1.0, "End Time (s)": 2.5, "Low Freq (Hz)": 1000, "High Freq (Hz)": 4000, "Species eBird Code": "alt_code"},
            {"Filename": "WGH_0001_001_20200101_060000.flac", "Start Time (s)": 2.0, "End Time (s)": 3.5, "Low Freq (Hz)": 2000, "High Freq (Hz)": 5000, "Species eBird Code": "mawthr1"},
        ]
    ).to_csv(meta_dir / "annotation.csv", index=False)

    sp_yaml = tmp_path / "species.yaml"
    sp_yaml.write_text(
        yaml.safe_dump(
            {
                "known_species_ids": ["rewbul"],
                "holdout_unfamiliar_species_ids": ["mawthr1"],
                "species": [
                    {"primary_label": "rewbul", "scientific_name": "Pycnonotus jocosus"},
                    {"primary_label": "mawthr1", "scientific_name": "Myophonus horsfieldii"},
                ],
            }
        ),
        encoding="utf-8",
    )

    rec_df, overlap_df, summary = analyse_soundscape_metadata(meta_dir, sp_yaml)
    assert summary["overlapping_selected_species_count"] == 2
    assert summary["recordings_with_temporal_overlap"] == 1
    assert rec_df.loc[0, "known_species_present"] == "rewbul"
    assert rec_df.loc[0, "unfamiliar_species_present"] == "mawthr1"
    assert len(overlap_df) == 2


def test_camera_trap_sampling_empty_frames_and_validation(tmp_path: Path) -> None:
    bbox_json = tmp_path / "bboxes.json"
    img_json = tmp_path / "images.json"
    bbox_json.write_text(
        json.dumps(
            {
                "categories": [{"id": 11, "name": "bird"}, {"id": 6, "name": "bobcat"}, {"id": 99, "name": "human"}],
                "images": [
                    {"id": "img1", "file_name": "a.jpg", "seq_id": "s1", "location": "loc1", "width": 1000, "height": 800, "date_captured": "2012-01-01 10:00:00"},
                    {"id": "img2", "file_name": "b.jpg", "seq_id": "s2", "location": "loc2", "width": 1000, "height": 800, "date_captured": "2012-01-01 11:00:00"},
                    {"id": "img3", "file_name": "c.jpg", "seq_id": "s3", "location": "loc3", "width": 1000, "height": 800, "date_captured": "2012-01-01 23:30:00"},
                    {"id": "img_human", "file_name": "h.jpg", "seq_id": "s4", "location": "loc4", "width": 1000, "height": 800, "date_captured": "2012-01-01 12:00:00"},
                ],
                "annotations": [
                    {"image_id": "img1", "category_id": 11, "bbox": [200, 200, 150, 150]},
                    {"image_id": "img2", "category_id": 11, "bbox": [100, 100, 120, 120]},
                    {"image_id": "img2", "category_id": 6, "bbox": [400, 300, 200, 200]},
                    {"image_id": "img3", "category_id": 6, "bbox": [200, 200, 100, 100]},
                    {"image_id": "img_human", "category_id": 99, "bbox": [100, 100, 100, 200]},
                ],
            }
        ),
        encoding="utf-8",
    )
    img_json.write_text(
        json.dumps(
            {
                "categories": [{"id": 30, "name": "empty"}],
                "images": [{"id": "img_empty", "file_name": "e.jpg", "seq_id": "s5", "location": "loc5", "width": 1000, "height": 800, "date_captured": "2012-01-01 14:00:00"}],
                "annotations": [{"image_id": "img_empty", "category_id": 30}],
            }
        ),
        encoding="utf-8",
    )

    plan = build_caltech_sampling_plan(bbox_json, img_json, per_bucket_target=5)
    assert "img_human" not in set(plan["image_id"])
    assert "EMPTY_FRAME" in set(plan["scenario_bucket"])
    assert int(plan.loc[plan["scenario_bucket"] == "EMPTY_FRAME", "bbox_count"].iloc[0]) == 0
    assert "MULTI_ANIMAL" in set(plan["scenario_bucket"])
    assert "LOW_LIGHT_OR_IR" in set(plan["scenario_bucket"])

    jpg = tmp_path / "ir.jpg"
    _write_jpg(jpg, color=(25, 25, 25))
    check = validate_camera_trap_image(jpg)
    assert check["valid"] is True
    assert check["estimated_grayscale_ir"] is True


def test_supplementary_registry_separation_and_workspace_integrity(tmp_path: Path) -> None:
    # Build minimal isolated registry fixture combining ESC-50 + Camera Trap + Soundscape
    _write_wav(tmp_path / "datasets/raw/noise/esc50/audio/1-100-A-10.wav")
    _write_wav(tmp_path / "datasets/raw/soundscapes/western_ghats/audio/ss1.flac")
    _write_jpg(tmp_path / "datasets/raw/images/camera_traps/empty_frame/e1.jpg")

    esc_csv = tmp_path / "esc50_manifest.csv"
    pd.DataFrame(
        [
            {
                "filename": "1-100-A-10.wav",
                "category": "rain",
                "source_group_id": "esc50_fold1_src100",
                "echoes_noise_group": "NATURAL_ENVIRONMENTAL",
                "is_bird_related": False,
                "noise_augmentation_eligible": True,
                "environmental_eval_eligible": True,
                "licence": "CC BY 3.0",
                "local_path": "datasets/raw/noise/esc50/audio/1-100-A-10.wav",
                "duration_sec": 0.25,
                "sample_rate": 44100,
                "file_size_bytes": (tmp_path / "datasets/raw/noise/esc50/audio/1-100-A-10.wav").stat().st_size,
                "sha256": "e" * 64,
                "validation_status": "VALID",
            }
        ]
    ).to_csv(esc_csv, index=False)

    ss_csv = tmp_path / "soundscape_manifest.csv"
    pd.DataFrame(
        [
            {
                "filename": "ss1.flac",
                "site_id": "WGH_0001",
                "recording_date": "2020-01-01",
                "local_path": "datasets/raw/soundscapes/western_ghats/audio/ss1.flac",
                "duration_sec": 0.25,
                "sample_rate": 44100,
                "file_size_bytes": (tmp_path / "datasets/raw/soundscapes/western_ghats/audio/ss1.flac").stat().st_size,
                "sha256": "s" * 64,
                "validation_status": "VALID",
            }
        ]
    ).to_csv(ss_csv, index=False)

    cam_csv = tmp_path / "camera_trap_manifest.csv"
    pd.DataFrame(
        [
            {
                "image_id": "e1",
                "file_name": "e1.jpg",
                "scenario_bucket": "EMPTY_FRAME",
                "categories": "empty",
                "annotation_type": "ground_truth_empty",
                "annotation_confidence": "verified_ground_truth",
                "location": "1",
                "seq_id": "seq1",
                "rights_holder": "Tester",
                "licence": "CDLA-Permissive",
                "date_captured": "2012-01-01 12:00:00",
                "local_path": "datasets/raw/images/camera_traps/empty_frame/e1.jpg",
                "width": 80,
                "height": 60,
                "file_size_bytes": (tmp_path / "datasets/raw/images/camera_traps/empty_frame/e1.jpg").stat().st_size,
                "sha256": "c" * 64,
                "validation_status": "VALID",
            }
        ]
    ).to_csv(cam_csv, index=False)

    reg_df, reg_sum = build_unified_dataset_registry(
        audio_status_csv=None,
        image_manifest_csv=None,
        project_root=tmp_path,
        esc50_manifest_csv=esc_csv,
        soundscape_manifest_csv=ss_csv,
        camera_trap_manifest_csv=cam_csv,
    )
    assert reg_sum["total_records"] == 3
    assert reg_df["species_code"].isna().all()
    assert bool(reg_df.loc[reg_df["dataset_purpose"] == "SOUNDSCAPE_EVALUATION", "training_eligible"].iloc[0]) is False
    assert bool(reg_df.loc[reg_df["dataset_purpose"] == "CAMERA_TRAP_EVALUATION", "training_eligible"].iloc[0]) is False

    # Verify live workspace Phase 3B integrity report if already generated
    real_integrity = PROJECT_ROOT / "reports" / "phase3b_integrity_check.json"
    if real_integrity.is_file():
        res = verify_phase3b_integrity.verify_phase3b_integrity(PROJECT_ROOT, decode_all=False)
        assert res["overall_integrity_pass"] is True
