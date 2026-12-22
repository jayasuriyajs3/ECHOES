"""Phase 3A automated tests for audio/image manifests, validation, resumption, and registry."""

from __future__ import annotations

from pathlib import Path
import sys
import zipfile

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

from echoes.ingestion.audio_downloader import (  # noqa: E402
    download_audio_from_manifest,
    extract_audio_from_archive,
    is_safe_zip_member,
    order_pending_balanced,
    parse_retry_after,
    validate_audio_file,
)
from echoes.ingestion.image_downloader import (  # noqa: E402
    _select_eligible_photo,
    validate_image_file,
)
from echoes.ingestion.manifest import build_audio_download_manifest  # noqa: E402
from echoes.ingestion.registry import build_unified_dataset_registry  # noqa: E402


def _write_test_ogg(path: Path, sr: int = 32000, duration_sec: float = 0.5) -> None:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wave, sr, format="OGG", subtype="VORBIS")


def _write_test_jpg(path: Path, size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=(30, 120, 80))
    img.save(path, format="JPEG")


def test_audio_manifest_and_secondary_label_quarantine(tmp_path: Path) -> None:
    species_yaml = tmp_path / "species.yaml"
    species_yaml.write_text(
        yaml.safe_dump(
            {
                "known_species_ids": ["sp_k1"],
                "holdout_unfamiliar_species_ids": ["sp_u1"],
            }
        ),
        encoding="utf-8",
    )
    meta_csv = tmp_path / "train_metadata.csv"
    pd.DataFrame(
        [
            {
                "primary_label": "sp_k1",
                "secondary_labels": "[]",
                "scientific_name": "Known sp",
                "common_name": "Known Bird",
                "filename": "sp_k1/XC1001.ogg",
                "author": "Author A",
                "latitude": 11.4,
                "longitude": 76.7,
                "rating": 4.5,
                "url": "https://www.xeno-canto.org/1001",
                "license": "CC BY-NC-SA 4.0",
            },
            {
                "primary_label": "sp_k1",
                "secondary_labels": "['sp_u1']",
                "scientific_name": "Known sp",
                "common_name": "Known Bird",
                "filename": "sp_k1/XC1002.ogg",
                "author": "Author B",
                "latitude": 11.5,
                "longitude": 76.8,
                "rating": 4.0,
                "url": "https://www.xeno-canto.org/1002",
                "license": "CC BY-NC-SA 4.0",
            },
            {
                "primary_label": "sp_u1",
                "secondary_labels": "[]",
                "scientific_name": "Unfam sp",
                "common_name": "Unfam Bird",
                "filename": "sp_u1/XC1001.ogg",
                "author": "Author C",
                "latitude": 10.3,
                "longitude": 77.2,
                "rating": 5.0,
                "url": "https://www.xeno-canto.org/1003",
                "license": "CC BY-NC-SA 4.0",
            },
        ]
    ).to_csv(meta_csv, index=False)

    manifest_df, summary = build_audio_download_manifest(meta_csv, species_yaml)
    assert summary["total_selected_recordings"] == 3
    assert summary["quarantined_recordings"] == 1
    assert summary["clean_known_eligible_recordings"] == 1
    assert summary["duplicate_source_ids"] == 2  # XC1001 appears twice

    q_row = manifest_df[manifest_df["original_filename"] == "sp_k1/XC1002.ogg"].iloc[0]
    assert q_row["quarantine_status"] == "QUARANTINED"
    assert "sp_u1" in q_row["quarantine_reason"]
    assert q_row["target_local_path"].startswith("datasets/raw/audio/quarantine/sp_k1/")
    assert bool(q_row["clean_known_eligible"]) is False


def test_audio_and_image_validation_and_corruption_handling(tmp_path: Path) -> None:
    good_ogg = tmp_path / "good.ogg"
    _write_test_ogg(good_ogg)
    aud_res = validate_audio_file(good_ogg)
    assert aud_res["valid"] is True
    assert aud_res["sample_rate"] == 32000
    assert aud_res["channels"] == 1
    assert aud_res["duration_sec"] > 0.4
    assert len(aud_res["sha256"]) == 64

    bad_ogg = tmp_path / "corrupt.ogg"
    bad_ogg.write_bytes(b"not-a-valid-ogg-stream")
    bad_aud_res = validate_audio_file(bad_ogg)
    assert bad_aud_res["valid"] is False

    zero_ogg = tmp_path / "empty.ogg"
    zero_ogg.write_bytes(b"")
    assert validate_audio_file(zero_ogg)["valid"] is False

    good_jpg = tmp_path / "good.jpg"
    _write_test_jpg(good_jpg, size=(120, 90))
    img_res = validate_image_file(good_jpg)
    assert img_res["valid"] is True
    assert img_res["width"] == 120
    assert img_res["height"] == 90
    assert img_res["image_format"] == "JPEG"
    assert len(img_res["phash"]) > 0

    bad_jpg = tmp_path / "corrupt.jpg"
    bad_jpg.write_bytes(b"\xff\xd8\xff\xe0corrupted-bytes")
    assert validate_image_file(bad_jpg)["valid"] is False


def test_photo_license_filtering() -> None:
    obs_arr_only = {"photos": [{"id": 1, "license_code": None, "url": "https://x/square.jpg"}]}
    assert _select_eligible_photo(obs_arr_only) is None

    obs_mixed = {
        "photos": [
            {"id": 1, "license_code": "all-rights-reserved", "url": "https://x/1/square.jpg"},
            {"id": 2, "license_code": "cc-by-nc", "url": "https://x/2/square.jpg"},
        ]
    }
    picked = _select_eligible_photo(obs_mixed)
    assert picked is not None and picked["id"] == 2


def test_audio_download_resumption_and_zip_handling(tmp_path: Path) -> None:
    manifest_csv = tmp_path / "audio_download_manifest.csv"
    status_csv = tmp_path / "audio_download_status.csv"
    pd.DataFrame(
        [
            {
                "primary_label": "sp1",
                "secondary_labels": "[]",
                "secondary_label_list": "",
                "scientific_name": "Sp one",
                "common_name": "Species One",
                "original_filename": "sp1/XC1.ogg",
                "kaggle_file_path": "train_audio/sp1/XC1.ogg",
                "target_local_path": "datasets/raw/audio/known/sp1/XC1.ogg",
                "recording_author": "A",
                "latitude": 11.0,
                "longitude": 76.5,
                "quality_rating": 4.0,
                "recording_url": "https://www.xeno-canto.org/1",
                "license": "CC BY-NC-SA 4.0",
                "source_identifier": "XC1",
                "observation_role": "KNOWN",
                "quarantine_status": "CLEAN",
                "quarantine_reason": "",
                "clean_known_eligible": True,
                "duplicate_source_id": False,
                "duplicate_url": False,
            },
            {
                "primary_label": "sp1",
                "secondary_labels": "[]",
                "secondary_label_list": "",
                "scientific_name": "Sp one",
                "common_name": "Species One",
                "original_filename": "sp1/XC2.ogg",
                "kaggle_file_path": "train_audio/sp1/XC2.ogg",
                "target_local_path": "datasets/raw/audio/known/sp1/XC2.ogg",
                "recording_author": "B",
                "latitude": 11.1,
                "longitude": 76.6,
                "quality_rating": 5.0,
                "recording_url": "https://www.xeno-canto.org/2",
                "license": "CC BY-NC-SA 4.0",
                "source_identifier": "XC2",
                "observation_role": "KNOWN",
                "quarantine_status": "CLEAN",
                "quarantine_reason": "",
                "clean_known_eligible": True,
                "duplicate_source_id": False,
                "duplicate_url": False,
            },
        ]
    ).to_csv(manifest_csv, index=False)

    # Pre-populate XC1 as already downloaded & valid
    _write_test_ogg(tmp_path / "datasets/raw/audio/known/sp1/XC1.ogg")

    calls: list[str] = []

    def mock_dl(kaggle_path: str, stage_dir: Path) -> Path:
        calls.append(kaggle_path)
        ogg_tmp = stage_dir / "inner.ogg"
        _write_test_ogg(ogg_tmp)
        zip_path = stage_dir / "XC2.ogg.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(ogg_tmp, arcname="XC2.ogg")
        ogg_tmp.unlink()
        # Return extracted path via audio_downloader helper expectation
        from echoes.ingestion.audio_downloader import _extract_if_zip

        return _extract_if_zip(zip_path, stage_dir, "XC2.ogg")

    df1, s1 = download_audio_from_manifest(
        manifest_csv, status_csv, tmp_path, max_workers=1, downloader_fn=mock_dl
    )
    assert s1["skipped_existing_valid"] == 1
    assert s1["newly_downloaded_valid"] == 1
    assert calls == ["train_audio/sp1/XC2.ogg"]
    assert len(df1) == 2

    # Second run must skip both without calling downloader_fn
    calls.clear()
    _, s2 = download_audio_from_manifest(
        manifest_csv, status_csv, tmp_path, max_workers=1, downloader_fn=mock_dl
    )
    assert s2["skipped_existing_valid"] == 2
    assert s2["newly_downloaded_valid"] == 0
    assert calls == []


def test_registry_and_real_workspace_manifest_consistency(tmp_path: Path) -> None:
    # Isolated registry fixture
    _write_test_ogg(tmp_path / "datasets/raw/audio/known/sp1/XC1.ogg")
    _write_test_jpg(tmp_path / "datasets/raw/images/unfamiliar/sp2/inat_10_20.jpg")

    aud_status = tmp_path / "audio_status.csv"
    pd.DataFrame(
        [
            {
                "primary_label": "sp1",
                "scientific_name": "Sp one",
                "common_name": "Known Bird",
                "original_filename": "sp1/XC1.ogg",
                "source_identifier": "XC1",
                "local_path": "datasets/raw/audio/known/sp1/XC1.ogg",
                "recording_author": "Auth1",
                "license": "CC BY-NC-SA 4.0",
                "latitude": None,
                "longitude": None,
                "quality_rating": 4.0,
                "duration_sec": 0.5,
                "sample_rate": 32000,
                "file_size_bytes": (tmp_path / "datasets/raw/audio/known/sp1/XC1.ogg").stat().st_size,
                "sha256": "a" * 64,
                "validation_status": "VALID",
                "observation_role": "KNOWN",
                "quarantine_status": "CLEAN",
                "quarantine_reason": "",
            }
        ]
    ).to_csv(aud_status, index=False)

    img_manifest = tmp_path / "image_manifest.csv"
    pd.DataFrame(
        [
            {
                "species_code": "sp2",
                "scientific_name": "Sp two",
                "observation_id": 10,
                "photo_id": 20,
                "photographer": "Photog1",
                "photo_license": "cc-by",
                "latitude": 11.4,
                "longitude": 76.7,
                "observation_date": "2024-02-01",
                "local_path": "datasets/raw/images/unfamiliar/sp2/inat_10_20.jpg",
                "width": 64,
                "height": 48,
                "file_size_bytes": (tmp_path / "datasets/raw/images/unfamiliar/sp2/inat_10_20.jpg").stat().st_size,
                "sha256": "b" * 64,
                "validation_status": "VALID",
                "observation_role": "UNFAMILIAR",
            }
        ]
    ).to_csv(img_manifest, index=False)

    reg_df, reg_sum = build_unified_dataset_registry(aud_status, img_manifest, tmp_path)
    assert reg_sum["total_records"] == 2
    assert set(reg_df["split_status"]) == {"UNASSIGNED"}
    assert set(reg_df["observation_role"]) == {"KNOWN", "UNFAMILIAR"}

    # Check actual workspace manifest-to-file consistency if generated
    real_reg = PROJECT_ROOT / "datasets/metadata/dataset_registry.csv"
    if real_reg.is_file():
        rdf = pd.read_csv(real_reg, low_memory=False)
        assert not rdf.empty
        if (PROJECT_ROOT / "datasets/splits/split_summary.json").is_file():
            assert not (rdf["split_status"] == "UNASSIGNED").any()
        else:
            assert (rdf["split_status"] == "UNASSIGNED").all()
        sample_paths = rdf["local_path"].head(25).tolist()
        for rel in sample_paths:
            assert (PROJECT_ROOT / rel).is_file(), f"Missing registered file: {rel}"

        # Known and unfamiliar species must never overlap in registry
        known_sp = set(rdf.loc[rdf["observation_role"] == "KNOWN", "species_code"])
        unfam_sp = set(rdf.loc[rdf["observation_role"] == "UNFAMILIAR", "species_code"])
        assert known_sp.isdisjoint(unfam_sp)


def test_selective_archive_extraction_fallback(tmp_path: Path) -> None:
    manifest_csv = tmp_path / "audio_download_manifest.csv"
    status_csv = tmp_path / "audio_download_status.csv"
    pd.DataFrame(
        [
            {
                "primary_label": "sp1",
                "secondary_labels": "[]",
                "secondary_label_list": "",
                "scientific_name": "Sp one",
                "common_name": "Species One",
                "original_filename": "sp1/XC10.ogg",
                "kaggle_file_path": "train_audio/sp1/XC10.ogg",
                "target_local_path": "datasets/raw/audio/known/sp1/XC10.ogg",
                "recording_author": "A",
                "latitude": 11.0,
                "longitude": 76.5,
                "quality_rating": 4.0,
                "recording_url": "https://www.xeno-canto.org/10",
                "license": "CC BY-NC-SA 4.0",
                "source_identifier": "XC10",
                "observation_role": "KNOWN",
                "quarantine_status": "CLEAN",
                "quarantine_reason": "",
                "clean_known_eligible": True,
                "duplicate_source_id": False,
                "duplicate_url": False,
            }
        ]
    ).to_csv(manifest_csv, index=False)

    ogg_src = tmp_path / "XC10.ogg"
    _write_test_ogg(ogg_src)
    extra_ogg = tmp_path / "ignored.ogg"
    _write_test_ogg(extra_ogg)

    archive_zip = tmp_path / "birdclef-2024.zip"
    with zipfile.ZipFile(archive_zip, "w") as zf:
        zf.write(ogg_src, arcname="train_audio/sp1/XC10.ogg")
        zf.write(extra_ogg, arcname="train_audio/other/XC999.ogg")

    _, summary = extract_audio_from_archive(archive_zip, manifest_csv, status_csv, tmp_path)
    assert summary["newly_extracted_valid"] == 1
    assert (tmp_path / "datasets/raw/audio/known/sp1/XC10.ogg").is_file()
    assert not (tmp_path / "datasets/raw/audio/known/other/XC999.ogg").exists()


def test_retry_after_parsing_and_unsafe_zip_paths() -> None:
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("   ") is None
    assert is_safe_zip_member("train_audio/blhori1/XC1.ogg") is True
    assert is_safe_zip_member("../evil.ogg") is False
    assert is_safe_zip_member("/etc/passwd") is False
    assert is_safe_zip_member("C:\\Windows\\system.ini") is False


def test_species_balanced_round_robin_ordering() -> None:
    # sp_a already has 25, sp_b has 2, sp_c has 2 -> sp_b and sp_c must reach 20 before sp_a gets any
    pending = []
    for i in range(10):
        pending.append({"primary_label": "sp_a", "original_filename": f"sp_a/XC{i}.ogg", "source_identifier": f"XC{i}", "clean_known_eligible": True})
    for i in range(25):
        pending.append({"primary_label": "sp_b", "original_filename": f"sp_b/XC{i}.ogg", "source_identifier": f"XC{i}", "clean_known_eligible": True})
    for i in range(25):
        pending.append({"primary_label": "sp_c", "original_filename": f"sp_c/XC{i}.ogg", "source_identifier": f"XC{i}", "clean_known_eligible": True})

    ordered = order_pending_balanced(pending, {"sp_a": 25, "sp_b": 2, "sp_c": 2})
    first_36 = [r["primary_label"] for r in ordered[:36]]
    # First 36 picks bring sp_b (2->20) and sp_c (2->20) up to milestone 20; sp_a must not appear yet
    assert "sp_a" not in first_36
    assert first_36.count("sp_b") == 18
    assert first_36.count("sp_c") == 18


def test_http_429_retry_after_cooldown_and_failed_recovery(tmp_path: Path) -> None:
    import requests

    manifest_csv = tmp_path / "audio_download_manifest.csv"
    status_csv = tmp_path / "audio_download_status.csv"
    rows = []
    for i in range(1, 5):
        rows.append(
            {
                "primary_label": "sp1",
                "secondary_labels": "[]",
                "secondary_label_list": "",
                "scientific_name": "Sp one",
                "common_name": "Species One",
                "original_filename": f"sp1/XC{i}.ogg",
                "kaggle_file_path": f"train_audio/sp1/XC{i}.ogg",
                "target_local_path": f"datasets/raw/audio/known/sp1/XC{i}.ogg",
                "recording_author": "A",
                "latitude": 11.0,
                "longitude": 76.5,
                "quality_rating": 4.0,
                "recording_url": f"https://www.xeno-canto.org/{i}",
                "license": "CC BY-NC-SA 4.0",
                "source_identifier": f"XC{i}",
                "observation_role": "KNOWN",
                "quarantine_status": "CLEAN",
                "quarantine_reason": "",
                "clean_known_eligible": True,
                "duplicate_source_id": False,
                "duplicate_url": False,
            }
        )
    pd.DataFrame(rows).to_csv(manifest_csv, index=False)

    # Seed XC1 as previously FAILED so we verify failed-item recovery
    pd.DataFrame([{**rows[0], "local_path": "", "download_status": "FAILED", "validation_status": "FAILED", "file_size_bytes": 0, "sha256": "", "error_message": "HTTPError:429"}]).to_csv(status_csv, index=False)

    sleep_calls: list[float] = []
    attempts = {"count": 0}

    def fake_dl(kaggle_path: str, stage_dir: Path) -> Path:
        attempts["count"] += 1
        # First attempt returns HTTP 429 with Retry-After=4; then succeeds for XC1, then hits persistent 429s
        if attempts["count"] == 1:
            resp = requests.Response()
            resp.status_code = 429
            resp.headers["Retry-After"] = "4"
            raise requests.HTTPError("429 Too Many Requests", response=resp)
        if kaggle_path.endswith("XC1.ogg"):
            out = stage_dir / "XC1.ogg"
            _write_test_ogg(out)
            return out
        resp = requests.Response()
        resp.status_code = 429
        resp.headers["Retry-After"] = "3"
        raise requests.HTTPError("429 Too Many Requests", response=resp)

    df_out, summary = download_audio_from_manifest(
        manifest_csv=manifest_csv,
        status_csv=status_csv,
        project_root=tmp_path,
        max_workers=1,
        min_interval_sec=0.0,
        max_retries=2,
        max_consecutive_rate_limits=2,
        downloader_fn=fake_dl,
        sleep_fn=sleep_calls.append,
    )

    # XC1 (previously FAILED) recovered cleanly after Retry-After=4; then circuit-breaker halted on persistent 429s
    assert 4.0 in sleep_calls
    assert summary["newly_downloaded_valid"] == 1
    assert summary["halted_due_to_rate_limit"] is True
    xc1_row = df_out[df_out["original_filename"] == "sp1/XC1.ogg"].iloc[0]
    assert xc1_row["validation_status"] == "VALID"


def test_selective_archive_rejects_unsafe_zip_paths(tmp_path: Path) -> None:
    manifest_csv = tmp_path / "audio_download_manifest.csv"
    status_csv = tmp_path / "audio_download_status.csv"
    pd.DataFrame(
        [
            {
                "primary_label": "sp1",
                "secondary_labels": "[]",
                "secondary_label_list": "",
                "scientific_name": "Sp one",
                "common_name": "Species One",
                "original_filename": "../sp1/XC10.ogg",
                "kaggle_file_path": "../sp1/XC10.ogg",
                "target_local_path": "datasets/raw/audio/known/sp1/XC10.ogg",
                "recording_author": "A",
                "latitude": 11.0,
                "longitude": 76.5,
                "quality_rating": 4.0,
                "recording_url": "https://www.xeno-canto.org/10",
                "license": "CC BY-NC-SA 4.0",
                "source_identifier": "XC10",
                "observation_role": "KNOWN",
                "quarantine_status": "CLEAN",
                "quarantine_reason": "",
                "clean_known_eligible": True,
                "duplicate_source_id": False,
                "duplicate_url": False,
            }
        ]
    ).to_csv(manifest_csv, index=False)

    ogg_src = tmp_path / "XC10.ogg"
    _write_test_ogg(ogg_src)
    archive_zip = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_zip, "w") as zf:
        zf.write(ogg_src, arcname="../sp1/XC10.ogg")

    _, summary = extract_audio_from_archive(archive_zip, manifest_csv, status_csv, tmp_path)
    assert summary["unsafe_paths_rejected"] == 1
    assert summary["newly_extracted_valid"] == 0
