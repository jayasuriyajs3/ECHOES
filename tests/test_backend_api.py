"""Comprehensive backend API, SQLite session isolation, PDF, validation & artifact tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.artifacts import ensure_and_verify_artifacts
from backend.app.config import BackendSettings
from backend.app.main import create_app
from backend.app.providers.explanation import build_explanation_provider


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_echoes.db"
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{db_file.as_posix()}",
        preload_models_on_startup=True,
        rate_limit_per_minute=200,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        yield tc


def _get_real_sample_paths() -> tuple[Path, Path, Path, Path]:
    img_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_test.csv", nrows=3)
    aud_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "audio_test.csv", nrows=1)
    unfam_img = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "unfamiliar_image_test.csv", nrows=1)
    return (
        PROJECT_ROOT / str(img_test.iloc[0]["local_path"]),
        PROJECT_ROOT / str(aud_test.iloc[0]["local_path"]),
        PROJECT_ROOT / str(unfam_img.iloc[0]["local_path"]),
        PROJECT_ROOT / str(img_test.iloc[1]["local_path"]),
    )


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 32000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    wave = 0.08 * np.sin(2.0 * np.pi * 2400.0 * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV")
    return buf.getvalue()


def test_artifact_manifest_and_cpu_health_readiness(client: TestClient) -> None:
    # Health & readiness
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["success"] is True
    assert h.json()["data"]["status"] == "healthy"

    r = client.get("/api/ready")
    assert r.status_code == 200
    rdata = r.json()["data"]
    assert rdata["ready"] is True
    assert rdata["database_connected"] is True
    assert rdata["artifacts_verified"] is True
    assert rdata["models_loaded"] == {"image": True, "audio": True}
    assert rdata["device"] == "cpu"

    mi = client.get("/api/model-info")
    assert mi.status_code == 200
    assert mi.json()["data"]["num_known_classes"] == 10
    assert mi.json()["data"]["explanation_provider"]["adaption_ai_connected"] is False

    sp = client.get("/api/species")
    assert sp.status_code == 200
    codes = {item["species_code"] for item in sp.json()["data"]["species"]}
    assert len(codes) == 10
    assert not (codes & {"ashpri1", "grejun2", "mawthr1", "whcbar1"})


def test_stateless_predict_image_and_audio_and_validation_errors(client: TestClient) -> None:
    img_path, aud_path, _, _ = _get_real_sample_paths()

    with img_path.open("rb") as fh:
        ri = client.post("/api/predict/image", files={"image": ("test.jpg", fh, "image/jpeg")})
    assert ri.status_code == 200
    assert ri.json()["data"]["prediction"]["status"] == "OK"
    assert len(ri.json()["data"]["prediction"]["top3_predictions"]) == 3

    with aud_path.open("rb") as fh:
        ra = client.post("/api/predict/audio", files={"audio": ("test.ogg", fh, "audio/ogg")})
    assert ra.status_code == 200
    assert ra.json()["data"]["prediction"]["status"] == "OK"
    assert len(ra.json()["data"]["prediction"]["top3_predictions"]) == 3

    # WAV synthetic check
    wav_bytes = _make_wav_bytes()
    rw = client.post("/api/predict/audio", files={"audio": ("tone.wav", wav_bytes, "audio/wav")})
    assert rw.status_code == 200

    # Invalid file extension & corrupted content & missing upload
    bad_ext = client.post("/api/predict/image", files={"image": ("bad.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 415
    assert bad_ext.json()["success"] is False

    bad_img = client.post("/api/predict/image", files={"image": ("corrupt.jpg", b"notanimage", "image/jpeg")})
    assert bad_img.status_code == 422

    # Tiny image (< 16px)
    tiny_buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(tiny_buf, format="PNG")
    bad_dim = client.post("/api/predict/image", files={"image": ("tiny.png", tiny_buf.getvalue(), "image/png")})
    assert bad_dim.status_code == 422

    # Investigate without any files -> 422
    no_files = client.post("/api/investigate", data={"latitude": "11.4", "longitude": "76.7"})
    assert no_files.status_code == 422

    # Invalid coordinates -> 422
    bad_coords = client.post(
        "/api/investigate",
        files={"audio": ("tone.wav", wav_bytes, "audio/wav")},
        data={"latitude": "120.0", "longitude": "76.7"},
    )
    assert bad_coords.status_code == 422

    half_coords = client.post(
        "/api/investigate",
        files={"audio": ("tone.wav", wav_bytes, "audio/wav")},
        data={"latitude": "11.4"},
    )
    assert half_coords.status_code == 422


def test_investigation_sqlite_dashboard_session_isolation_clusters_and_pdf(client: TestClient) -> None:
    img_path, aud_path, unfam_img_path, known_img_path = _get_real_sample_paths()
    sess_a = {"X-Echoes-Session": "session-alpha-001"}
    sess_b = {"X-Echoes-Session": "session-beta-002"}

    # Empty state dashboard for session A must report honest zeros
    empty_dash = client.get("/api/dashboard/summary", headers=sess_a)
    assert empty_dash.status_code == 200
    assert empty_dash.json()["data"]["total_observations"] == 0
    assert empty_dash.json()["data"]["average_inference_time_ms"] == 0.0

    # 1. Image-only in session A
    with img_path.open("rb") as f_i:
        res_img = client.post(
            "/api/investigate",
            headers=sess_a,
            files={"image": (img_path.name, f_i, "image/jpeg")},
            data={"latitude": "11.41", "longitude": "76.70", "location_name": "Nilgiris Plot 1", "observation_timestamp": "2026-04-02T07:15:00Z"},
        )
    assert res_img.status_code == 200
    obs_img_id = res_img.json()["data"]["observation_id"]

    # 2. Audio-only in session A
    with aud_path.open("rb") as f_a:
        res_aud = client.post(
            "/api/investigate",
            headers=sess_a,
            files={"audio": (aud_path.name, f_a, "audio/ogg")},
        )
    assert res_aud.status_code == 200

    # 3. Multimodal in session A + unfamiliar image + known image check
    with img_path.open("rb") as f_i, aud_path.open("rb") as f_a:
        res_mm = client.post(
            "/api/investigate",
            headers=sess_a,
            files={
                "image": (img_path.name, f_i, "image/jpeg"),
                "audio": (aud_path.name, f_a, "audio/ogg"),
            },
            data={"latitude": "11.42", "longitude": "76.69", "user_notes": "Pair test"},
        )
    assert res_mm.status_code == 200
    obs_mm_id = res_mm.json()["data"]["observation_id"]

    # Known species image observation so strict KNOWN species-distribution count >= 1
    with known_img_path.open("rb") as f_k:
        res_known = client.post(
            "/api/investigate",
            headers=sess_a,
            files={"image": (known_img_path.name, f_k, "image/jpeg")},
        )
    assert res_known.status_code == 200

    # Also test unfamiliar observation to exercise alert/cluster DB storage
    with unfam_img_path.open("rb") as f_u:
        res_unfam = client.post(
            "/api/investigate",
            headers=sess_a,
            files={"image": (unfam_img_path.name, f_u, "image/jpeg")},
        )
    assert res_unfam.status_code == 200

    # Verify session A observation list & dashboard match exact DB rows (5 total)
    list_a = client.get("/api/observations", headers=sess_a)
    assert list_a.status_code == 200
    assert list_a.json()["data"]["total"] == 5

    dash_a = client.get("/api/dashboard/summary", headers=sess_a)
    assert dash_a.json()["data"]["total_observations"] == 5
    assert dash_a.json()["data"]["modality_usage"] == {"image_only": 3, "audio_only": 1, "multimodal": 1}
    assert dash_a.json()["data"]["average_inference_time_ms"] > 0.0

    sp_dist = client.get("/api/dashboard/species-distribution", headers=sess_a)
    assert sp_dist.status_code == 200
    assert len(sp_dist.json()["data"]["species"]) >= 1
    assert "unfamiliar_references" in sp_dist.json()["data"]
    assert "priority_distribution" in sp_dist.json()["data"]

    as_dist = client.get("/api/dashboard/assessment-distribution", headers=sess_a)
    assert as_dist.status_code == 200

    tl = client.get("/api/dashboard/timeline", headers=sess_a)
    assert tl.status_code == 200 and len(tl.json()["data"]["timeline"]) == 1

    cl = client.get("/api/unfamiliar/clusters", headers=sess_a)
    assert cl.status_code == 200

    al = client.get("/api/alerts", headers=sess_a)
    assert al.status_code == 200

    # Session B isolation: MUST see zero observations, zero dashboard rows, and 404 on session A IDs
    assert client.get("/api/observations", headers=sess_b).json()["data"]["total"] == 0
    assert client.get("/api/dashboard/summary", headers=sess_b).json()["data"]["total_observations"] == 0
    assert client.get(f"/api/observations/{obs_img_id}", headers=sess_b).status_code == 404
    assert client.get(f"/api/reports/{obs_img_id}/download", headers=sess_b).status_code == 404
    assert client.delete(f"/api/observations/{obs_img_id}", headers=sess_b).status_code == 404

    # PDF generation + download for session A
    rep_meta = client.get(f"/api/reports/{obs_mm_id}", headers=sess_a)
    assert rep_meta.status_code == 200
    pdf_resp = client.get(f"/api/reports/{obs_mm_id}/download", headers=sess_a)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    # Observation retrieval & deletion
    det = client.get(f"/api/observations/{obs_img_id}", headers=sess_a)
    assert det.status_code == 200
    assert det.json()["data"]["location_name"] == "Nilgiris Plot 1"

    del_resp = client.delete(f"/api/observations/{obs_img_id}", headers=sess_a)
    assert del_resp.status_code == 200
    assert del_resp.json()["data"]["deleted"] is True
    assert client.get(f"/api/observations/{obs_img_id}", headers=sess_a).status_code == 404
    assert client.get("/api/observations", headers=sess_a).json()["data"]["total"] == 4


def test_artifact_manifest_checksums_and_provider_fallback() -> None:
    settings = BackendSettings(project_root=PROJECT_ROOT, verify_artifact_hashes=True)
    report = ensure_and_verify_artifacts(settings)
    assert report["status"] == "OK"
    assert report["verified_count"] == 14

    # Requesting adaption_ai without endpoint/credentials cleanly falls back to deterministic
    s_adapt = BackendSettings(project_root=PROJECT_ROOT, explanation_provider="adaption_ai")
    prov = build_explanation_provider(s_adapt)
    assert prov.provider_name in {"deterministic_evidence_engine_v2", "deterministic_fallback"}
    assert prov.is_connected is False
