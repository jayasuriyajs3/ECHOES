"""Automated tests for dashboard scientific integrity, species distribution rules, and DB health/readiness."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import uuid

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import BackendSettings
from backend.app.db.database import DatabaseManager
from backend.app.db.models import InvestigationResultRecord, ObservationRecord
from backend.app.main import create_app


def _seed_observation(
    db,
    *,
    session_id: str,
    modality: str,
    assessment: str,
    species_code: str | None,
    common_name: str | None,
    sci_name: str | None,
    conf: float,
    priority: str,
    is_duplicate: bool = False,
    img_sha: str | None = None,
    aud_sha: str | None = None,
) -> str:
    obs_id = f"obs_{uuid.uuid4().hex[:10]}"
    db.add(
        ObservationRecord(
            id=obs_id,
            session_id=session_id,
            modality=modality,
            image_filename="img.jpg" if modality in {"image", "multimodal"} else None,
            audio_filename="aud.ogg" if modality in {"audio", "multimodal"} else None,
            assessment=assessment,
            candidate_species=species_code,
            common_name=common_name,
            scientific_name=sci_name,
            confidence=conf,
            uncertainty_entropy=0.3,
            uncertainty_margin=0.4,
            evidence_agreement="TEST",
            investigation_priority=priority,
            recommended_action="LOG_KNOWN_SPECIES_OBSERVATION",
            explanation="Test explanation.",
            explanation_source="deterministic_evidence_engine_v2",
            processing_time_ms=25.0,
            image_sha256=img_sha,
            audio_sha256=aud_sha,
            evidence_fingerprint=f"fp:{obs_id}" if not is_duplicate else None,
            duplication_status="exact_duplicate" if is_duplicate else "unique",
            is_duplicate=is_duplicate,
            is_independent_evidence=not is_duplicate,
        )
    )
    db.add(
        InvestigationResultRecord(
            observation_id=obs_id,
            result_json=json.dumps({"observation_id": obs_id, "assessment": assessment, "confidence": conf}),
        )
    )
    return obs_id


def test_dashboard_strictly_separates_known_species_unfamiliar_ambiguous_noise_and_duplicates(tmp_path: Path) -> None:
    db_file = tmp_path / "dash_integrity.db"
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{db_file.as_posix()}",
        preload_models_on_startup=False,
    )
    app = create_app(settings_override=settings)
    db_mgr = DatabaseManager(settings.database_url)
    db_mgr.init_db()
    sess = "dash-sess-001"

    with db_mgr.SessionLocal() as db:
        _seed_observation(db, session_id=sess, modality="image", assessment="KNOWN", species_code="bladro1", common_name="Black Drongo", sci_name="Dicrurus macrocercus", conf=0.95, priority="LOW", img_sha="sha_k1")
        _seed_observation(db, session_id=sess, modality="image", assessment="KNOWN", species_code="bladro1", common_name="Black Drongo", sci_name="Dicrurus macrocercus", conf=0.95, priority="LOW", is_duplicate=True, img_sha="sha_k1")
        _seed_observation(db, session_id=sess, modality="image", assessment="POTENTIALLY_UNFAMILIAR", species_code="houcro1", common_name="House Crow", sci_name="Corvus splendens", conf=0.47, priority="CRITICAL", img_sha="sha_u1")
        _seed_observation(db, session_id=sess, modality="multimodal", assessment="AMBIGUOUS", species_code="asikoe2", common_name="Asian Koel", sci_name="Eudynamys scolopaceus", conf=0.78, priority="HIGH", img_sha="sha_a1", aud_sha="sha_a2")
        _seed_observation(db, session_id=sess, modality="audio", assessment="NOISE", species_code="whtkin2", common_name="White-throated Kingfisher", sci_name="Halcyon smyrnensis", conf=0.41, priority="LOW", aud_sha="sha_n1")
        _seed_observation(db, session_id=sess, modality="audio", assessment="INSUFFICIENT_EVIDENCE", species_code=None, common_name=None, sci_name=None, conf=0.0, priority="MEDIUM", aud_sha="sha_i1")
        db.commit()

    with TestClient(app) as tc:
        summary = tc.get("/api/dashboard/summary", headers={"X-Echoes-Session": sess}).json()["data"]
        assert summary["total_investigations"] == 6
        assert summary["duplicate_submissions"] == 1
        assert summary["independent_evidence_records"] == 5
        assert summary["known_observations"] == 1
        assert summary["potentially_unfamiliar_observations"] == 1
        assert summary["ambiguous_observations"] == 1
        assert summary["noise_observations"] == 1
        assert summary["insufficient_evidence_observations"] == 1
        assert summary["unique_known_species_count"] == 1
        assert summary["uploaded_files_count"] == 6  # 4 independent image/audio files + 1+1 multimodal = 6 files across independent records

        sp_data = tc.get("/api/dashboard/species-distribution", headers={"X-Echoes-Session": sess}).json()["data"]
        # Strictly KNOWN independent species only — no House Crow, no Asian Koel, no White-throated Kingfisher
        assert len(sp_data["species"]) == 1
        assert sp_data["species"][0]["species_code"] == "bladro1"
        assert sp_data["species"][0]["count"] == 1

        # Unfamiliar closest known references are reported separately
        assert len(sp_data["unfamiliar_references"]) == 1
        assert sp_data["unfamiliar_references"][0]["species_code"] == "houcro1"


def test_readiness_failure_when_models_not_loaded(tmp_path: Path) -> None:
    db_file = tmp_path / "ready_fail.db"
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{db_file.as_posix()}",
        preload_models_on_startup=False,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        h = tc.get("/api/health")
        assert h.status_code == 200
        r = tc.get("/api/ready")
        assert r.status_code == 200
        assert r.json()["data"]["ready"] is False
        assert r.json()["data"]["models_loaded"] == {"image": False, "audio": False}
