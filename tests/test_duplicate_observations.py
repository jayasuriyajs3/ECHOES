"""Automated tests for session-scoped SHA-256 duplicate detection, pHash near-duplicates, concurrency, and cluster integrity."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import uuid

from fastapi.testclient import TestClient
import pandas as pd
from PIL import Image, ImageFilter
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.config import BackendSettings
from backend.app.db.database import DatabaseManager
from backend.app.db.models import InvestigationResultRecord, ObservationRecord
from backend.app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "dup_test.db"
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{db_file.as_posix()}",
        preload_models_on_startup=True,
        rate_limit_per_minute=200,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        yield tc, settings


def _sample_files() -> tuple[Path, Path, Path, Path]:
    img_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_test.csv", nrows=3)
    aud_test = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "audio_test.csv", nrows=7)
    unfam_img = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "unfamiliar_image_test.csv", nrows=1)
    return (
        PROJECT_ROOT / str(img_test.iloc[1]["local_path"]),
        PROJECT_ROOT / str(aud_test.iloc[0]["local_path"]),
        PROJECT_ROOT / str(aud_test.iloc[5]["local_path"]),
        PROJECT_ROOT / str(unfam_img.iloc[0]["local_path"]),
    )


def test_exact_image_audio_multimodal_duplicates_and_filename_independence(client) -> None:
    tc, _ = client
    img_path, aud1_path, aud2_path, unfam_path = _sample_files()
    headers = {"X-Echoes-Session": "dup-session-01"}

    # 1. Exact image upload twice (second time under a completely different filename)
    img_bytes = img_path.read_bytes()
    r1 = tc.post("/api/investigate", headers=headers, files={"image": ("first_name.jpg", img_bytes, "image/jpeg")})
    assert r1.status_code == 200
    d1 = r1.json()["data"]
    assert not d1.get("duplicate_detected")
    assert d1.get("duplication_status") == "unique"

    r2 = tc.post("/api/investigate", headers=headers, files={"image": ("renamed_copy.jpg", img_bytes, "image/jpeg")})
    assert r2.status_code == 200
    d2 = r2.json()["data"]
    assert d2["duplicate_detected"] is True
    assert d2["observation_id"] == d1["observation_id"]
    assert tc.get("/api/observations", headers=headers).json()["data"]["total"] == 1

    # 2. Exact audio duplicate detection
    aud1_bytes = aud1_path.read_bytes()
    ra1 = tc.post("/api/investigate", headers=headers, files={"audio": ("clip_a.ogg", aud1_bytes, "audio/ogg")})
    assert ra1.status_code == 200
    assert tc.get("/api/observations", headers=headers).json()["data"]["total"] == 2

    ra2 = tc.post("/api/investigate", headers=headers, files={"audio": ("clip_b_same_bytes.ogg", aud1_bytes, "audio/ogg")})
    assert ra2.status_code == 200
    assert ra2.json()["data"]["duplicate_detected"] is True
    assert ra2.json()["data"]["observation_id"] == ra1.json()["data"]["observation_id"]
    assert tc.get("/api/observations", headers=headers).json()["data"]["total"] == 2

    # 3. Multimodal duplicate detection + shared image with DIFFERENT audio is NOT rejected
    aud2_bytes = aud2_path.read_bytes()
    rm1 = tc.post(
        "/api/investigate",
        headers=headers,
        files={
            "image": ("mm1.jpg", img_bytes, "image/jpeg"),
            "audio": ("mm1.ogg", aud1_bytes, "audio/ogg"),
        },
    )
    assert rm1.status_code == 200
    assert not rm1.json()["data"].get("duplicate_detected")

    rm2 = tc.post(
        "/api/investigate",
        headers=headers,
        files={
            "image": ("mm1_dup.jpg", img_bytes, "image/jpeg"),
            "audio": ("mm1_dup.ogg", aud1_bytes, "audio/ogg"),
        },
    )
    assert rm2.status_code == 200
    assert rm2.json()["data"]["duplicate_detected"] is True

    # Shared image + NEW audio -> recorded as independent partial_media_reuse observation
    rm_diff_aud = tc.post(
        "/api/investigate",
        headers=headers,
        files={
            "image": ("mm2.jpg", img_bytes, "image/jpeg"),
            "audio": ("new_aud.ogg", aud2_bytes, "audio/ogg"),
        },
    )
    assert rm_diff_aud.status_code == 200
    rm_diff_data = rm_diff_aud.json()["data"]
    assert not rm_diff_data.get("duplicate_detected")
    assert rm_diff_data["is_independent_evidence"] is True
    assert rm_diff_data["duplication_status"] == "partial_media_reuse"
    assert "image" in (rm_diff_data.get("reused_modalities") or {})

    # 4. Unfamiliar duplicate MUST NOT create a recurring cluster of size 2 or duplicate alerts
    unfam_bytes = unfam_path.read_bytes()
    ru1 = tc.post("/api/investigate", headers=headers, files={"image": ("unfam1.jpg", unfam_bytes, "image/jpeg")})
    assert ru1.status_code == 200
    assert ru1.json()["data"]["assessment"] == "POTENTIALLY_UNFAMILIAR"

    # Second identical unfamiliar submission (default duplicate check)
    ru2 = tc.post("/api/investigate", headers=headers, files={"image": ("unfam2.jpg", unfam_bytes, "image/jpeg")})
    assert ru2.status_code == 200 and ru2.json()["data"]["duplicate_detected"] is True

    # Even if intentionally recorded with allow_duplicate_record=true, it must NOT form a recurring biological cluster
    ru3 = tc.post(
        "/api/investigate",
        headers=headers,
        files={"image": ("unfam3_revision.jpg", unfam_bytes, "image/jpeg")},
        data={"allow_duplicate_record": "true", "location_name": "Updated Plot Label"},
    )
    assert ru3.status_code == 200
    ru3_data = ru3.json()["data"]
    assert ru3_data["is_duplicate"] is True
    assert ru3_data["is_independent_evidence"] is False
    assert ru3_data["duplicate_of_observation_id"] == ru1.json()["data"]["observation_id"]

    clusters = tc.get("/api/unfamiliar/clusters", headers=headers).json()["data"]["clusters"]
    # Singleton only (1 independent unfamiliar observation), never a false recurring pattern
    assert all(not c["is_recurring_group"] for c in clusters)


def test_near_duplicate_phash_and_cross_session_isolation(client) -> None:
    tc, _ = client
    img_path, _, _, _ = _sample_files()
    sess_a = {"X-Echoes-Session": "iso-session-a"}
    sess_b = {"X-Echoes-Session": "iso-session-b"}

    img_bytes = img_path.read_bytes()
    r_a = tc.post("/api/investigate", headers=sess_a, files={"image": ("orig.jpg", img_bytes, "image/jpeg")})
    assert r_a.status_code == 200

    # Session B submitting exact same file MUST NOT trigger duplicate warning from Session A or leak A's ID
    r_b = tc.post("/api/investigate", headers=sess_b, files={"image": ("orig.jpg", img_bytes, "image/jpeg")})
    assert r_b.status_code == 200
    db = r_b.json()["data"]
    assert not db.get("duplicate_detected")
    assert db["observation_id"] != r_a.json()["data"]["observation_id"]

    # Near-duplicate JPEG re-compression in Session A triggers warning without silent rejection
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.3))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=75)
    r_near = tc.post("/api/investigate", headers=sess_a, files={"image": ("recompressed.jpg", buf.getvalue(), "image/jpeg")})
    assert r_near.status_code == 200
    d_near = r_near.json()["data"]
    assert not d_near.get("duplicate_detected")
    assert d_near.get("near_duplicate_warning") is not None


def test_concurrent_duplicate_submissions_and_legacy_unverified_records(client) -> None:
    tc, settings = client
    img_path, _, _, _ = _sample_files()
    img_bytes = img_path.read_bytes()
    headers = {"X-Echoes-Session": "concurrent-sess-1"}

    def _submit(i: int):
        return tc.post(
            "/api/investigate",
            headers=headers,
            files={"image": (f"race_{i}.jpg", img_bytes, "image/jpeg")},
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(_submit, range(3)))

    assert all(r.status_code == 200 for r in responses)
    assert tc.get("/api/observations", headers=headers).json()["data"]["total"] == 1

    # Insert historical row without SHA-256 hashes -> marked "unverified" & listed cleanly
    db_mgr = DatabaseManager(settings.database_url)
    db_mgr.init_db()
    legacy_id = f"obs_legacy_{uuid.uuid4().hex[:8]}"
    with db_mgr.SessionLocal() as db:
        obs_row = ObservationRecord(
            id=legacy_id,
            session_id="concurrent-sess-1",
            modality="image",
            assessment="KNOWN",
            candidate_species="bladro1",
            common_name="Black Drongo",
            scientific_name="Dicrurus macrocercus",
            confidence=0.88,
            uncertainty_entropy=0.25,
            uncertainty_margin=0.60,
            evidence_agreement="SINGLE_MODALITY_IMAGE_ONLY",
            investigation_priority="LOW",
            recommended_action="LOG_KNOWN_SPECIES_OBSERVATION",
            explanation="Legacy observation record.",
            explanation_source="deterministic",
            processing_time_ms=10.0,
            image_sha256=None,
            audio_sha256=None,
            evidence_fingerprint=None,
            duplication_status="unverified",
            is_duplicate=False,
            is_independent_evidence=True,
        )
        db.add(obs_row)
        db.add(
            InvestigationResultRecord(
                observation_id=legacy_id,
                result_json=json.dumps({"observation_id": legacy_id, "assessment": "KNOWN", "confidence": 0.88}),
            )
        )
        db.commit()

    obs_list = tc.get("/api/observations", headers=headers).json()["data"]["items"]
    legacy_item = next(item for item in obs_list if item["observation_id"] == legacy_id)
    assert legacy_item["duplication_status"] == "unverified"
