"""FastAPI endpoint & Render lightweight memory tests for Phase 14F Ghost Population router."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import psutil
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.config import BackendSettings
from backend.app.main import create_app


def test_ghost_api_endpoints_and_pdf_report(tmp_path: Path) -> None:
    db_file = tmp_path / "ghost_api.db"
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        inference_runtime="onnx",
        database_url=f"sqlite:///{db_file.as_posix()}",
        preload_models_on_startup=False,
    )
    rss_before = psutil.Process().memory_info().rss / (1024 * 1024)
    app = create_app(settings_override=settings)
    with TestClient(app) as tc:
        r_sum = tc.get("/api/ghost/summary")
        assert r_sum.status_code == 200
        d_sum = r_sum.json()["data"]["summary"]
        assert d_sum["total_sites"] == 120
        assert d_sum["blind_predictions_count"] == 2400
        assert abs(d_sum["cal_cv_accuracy"] - 0.89167) < 1e-4
        assert abs(d_sum["roc_auc"] - 0.95145) < 1e-4
        assert d_sum["budget_used"] == 30
        assert d_sum["verification_sites_selected"] == 20

        r_tr = tc.get("/api/ghost/regional-trends?region=NORTH")
        assert r_tr.status_code == 200
        assert "NORTH" in r_tr.json()["data"]["CAL"]
        assert "NORTH" in r_tr.json()["data"]["BLIND"]
        assert "SOUTH" not in r_tr.json()["data"]["CAL"]

        assert tc.get("/api/ghost/regional-trends?region=INVALID").status_code == 422

        r_mc = tc.get("/api/ghost/model-comparison")
        assert r_mc.status_code == 200
        assert len(r_mc.json()["data"]["models"]) == 5

        r_sp = tc.get("/api/ghost/species?partition=BLIND&region=CENTRAL")
        assert r_sp.status_code == 200
        assert len(r_sp.json()["data"]["species"]) == 10

        r_ap = tc.get("/api/ghost/audit-plan")
        assert r_ap.status_code == 200
        ap = r_ap.json()["data"]
        assert ap["budget_used"] == 30
        assert ap["region_counts"] == {"CENTRAL": 4, "NORTH": 8, "SOUTH": 8}

        r_ins = tc.get("/api/ghost/insights")
        assert r_ins.status_code == 200
        assert len(r_ins.json()["data"]["insights"]) == 3

        r_pdf = tc.get("/api/ghost/report")
        assert r_pdf.status_code == 200
        assert r_pdf.headers["content-type"] == "application/pdf"
        assert r_pdf.content.startswith(b"%PDF-")
        reader = PdfReader(BytesIO(r_pdf.content))
        assert len(reader.pages) >= 2
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        assert "COGNEXA" in pdf_text
        assert "OTY114" in pdf_text
        assert "89.17%" in pdf_text

    # Confirm Ghost Population router & PDF overhead adds negligible incremental RSS (< 60 MB)
    rss_after = psutil.Process().memory_info().rss / (1024 * 1024)
    assert (rss_after - rss_before) < 60.0
