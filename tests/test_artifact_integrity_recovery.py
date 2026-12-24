"""Regression tests for SHA-256 artifact verification, CRLF/LF drift & atomic HF recovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.artifacts import ensure_and_verify_artifacts
from backend.app.config import BackendSettings


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_crlf_lf_drift_self_heals_atomically_from_pinned_hf(tmp_path: Path) -> None:
    root = tmp_path / "app"
    target_rel = "models/calibrated/calibration_config.json"
    canonical_bytes = b'{\r\n  "temperature": 1.256\r\n}\r\n'
    canonical_sha = _sha256_bytes(canonical_bytes)

    manifest_path = root / "models" / "artifact_manifest_onnx.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "artifacts": [
                    {
                        "path": target_rel,
                        "role": "temperature_calibration_config",
                        "required": True,
                        "size_bytes": len(canonical_bytes),
                        "sha256": canonical_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Simulate Linux Git checkout with LF normalization causing hash mismatch on pre-existing file
    drifted_file = root / target_rel
    drifted_file.parent.mkdir(parents=True, exist_ok=True)
    drifted_file.write_bytes(canonical_bytes.replace(b"\r\n", b"\n"))
    assert _sha256_bytes(drifted_file.read_bytes()) != canonical_sha

    hf_cache_file = tmp_path / "hf_cache_blob.json"
    hf_cache_file.write_bytes(canonical_bytes)

    settings = BackendSettings(
        project_root=root,
        inference_runtime="onnx",
        hf_model_repo="suriyajs03/echoes-wildlife-models",
        hf_model_revision="583f69a45c7fd6cb309fb28323e6f6761cf130b8",
        verify_artifact_hashes=True,
    )

    with patch("huggingface_hub.hf_hub_download", return_value=str(hf_cache_file)) as mock_dl:
        report = ensure_and_verify_artifacts(settings)

    mock_dl.assert_called_once()
    assert report["status"] == "OK"
    assert report["verified_count"] == 1
    assert report["replaced_mismatched_from_hf"] == [target_rel]
    assert report["hash_mismatches"] == []
    assert drifted_file.read_bytes() == canonical_bytes
    assert list(drifted_file.parent.glob("*.tmp")) == []


def test_corrupted_artifact_fails_strictly_without_bypass(tmp_path: Path) -> None:
    root = tmp_path / "app"
    target_rel = "configs/species.yaml"
    canonical_bytes = b"species:\n  - asikoe2\n"
    canonical_sha = _sha256_bytes(canonical_bytes)

    manifest_path = root / "models" / "artifact_manifest_onnx.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "artifacts": [
                    {
                        "path": target_rel,
                        "role": "species_taxonomy_config",
                        "required": True,
                        "size_bytes": len(canonical_bytes),
                        "sha256": canonical_sha,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    corrupt_target = root / target_rel
    corrupt_target.parent.mkdir(parents=True, exist_ok=True)
    corrupt_target.write_bytes(b"corrupted bytes")

    # Without hf_model_repo, must raise rather than silently accept corrupted file
    settings_no_repo = BackendSettings(
        project_root=root,
        inference_runtime="onnx",
        hf_model_repo=None,
        verify_artifact_hashes=True,
    )
    with pytest.raises(RuntimeError, match="hash_mismatches"):
        ensure_and_verify_artifacts(settings_no_repo)

    # With hf_model_repo returning corrupted remote file, temp staging verification must reject & clean temp file
    bad_hf_blob = tmp_path / "bad_hf_blob"
    bad_hf_blob.write_bytes(b"still corrupted")
    settings_with_repo = BackendSettings(
        project_root=root,
        inference_runtime="onnx",
        hf_model_repo="suriyajs03/echoes-wildlife-models",
        hf_model_revision="583f69a45c7fd6cb309fb28323e6f6761cf130b8",
        verify_artifact_hashes=True,
    )
    with patch("huggingface_hub.hf_hub_download", return_value=str(bad_hf_blob)):
        with pytest.raises(RuntimeError, match="failed SHA-256 check"):
            ensure_and_verify_artifacts(settings_with_repo)
    assert list(corrupt_target.parent.glob("*.tmp")) == []


def test_gitattributes_protects_runtime_artifacts_from_eol_conversion() -> None:
    gitattr = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for expected_pattern in [
        "configs/species.yaml -text",
        "configs/open_set_thresholds.json -text",
        "models/calibrated/calibration_config.json -text",
        "models/onnx/** -text",
        "datasets/processed/audio_normalization_stats.json -text",
        "datasets/metadata/known_ecological_profiles.json -text",
        "deployment/render/configs/** -text",
        "deployment/render/models/** -text",
        "deployment/render/datasets/** -text",
    ]:
        assert expected_pattern in gitattr
