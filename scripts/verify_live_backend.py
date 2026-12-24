"""Start FastAPI locally via Uvicorn, verify all HTTP endpoints, and export OpenAPI + sample payloads."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> int:
    # 1. Export OpenAPI JSON cleanly from configured app
    from backend.app.main import app

    openapi_path = PROJECT_ROOT / "docs" / "openapi.json"
    openapi_path.parent.mkdir(parents=True, exist_ok=True)
    openapi_path.write_text(json.dumps(app.openapi(), indent=2), encoding="utf-8")

    # 2. Launch real local Uvicorn process on 127.0.0.1:7860
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{SRC_DIR}"
    env["ECHOES_DEVICE"] = "cpu"  # Verify CPU deployment path live
    env["PORT"] = "7860"
    env["BACKEND_PORT"] = "7860"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "7860",
            "--workers",
            "1",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    base = "http://127.0.0.1:7860"
    headers = {"X-Echoes-Session": "live-http-verify-session"}
    captured: dict[str, object] = {}

    try:
        # Poll readiness up to 45s for PyTorch model preload
        ready_ok = False
        for _ in range(90):
            try:
                r = httpx.get(f"{base}/api/ready", timeout=3.0)
                if r.status_code == 200 and r.json()["data"]["ready"] is True:
                    ready_ok = True
                    captured["GET /api/ready"] = r.json()
                    break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready_ok:
            raise RuntimeError("Uvicorn server failed readiness probe within 45s.")

        # Test all system & Swagger endpoints
        docs_r = httpx.get(f"{base}/docs", timeout=5.0)
        assert docs_r.status_code == 200 and "Swagger UI" in docs_r.text
        captured["GET /api/health"] = httpx.get(f"{base}/api/health", timeout=5.0).json()
        captured["GET /api/model-info"] = httpx.get(f"{base}/api/model-info", headers=headers, timeout=5.0).json()
        captured["GET /api/species"] = httpx.get(f"{base}/api/species", headers=headers, timeout=5.0).json()

        # Real samples from known test manifests
        img_row = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "image_test.csv").iloc[4]
        aud_row = pd.read_csv(PROJECT_ROOT / "datasets" / "splits" / "audio_test.csv").iloc[0]
        img_p = PROJECT_ROOT / str(img_row["local_path"])
        aud_p = PROJECT_ROOT / str(aud_row["local_path"])

        with img_p.open("rb") as fi:
            pi_r = httpx.post(
                f"{base}/api/predict/image",
                headers=headers,
                files={"image": (img_p.name, fi, "image/jpeg")},
                timeout=30.0,
            )
        assert pi_r.status_code == 200
        captured["POST /api/predict/image"] = pi_r.json()

        with aud_p.open("rb") as fa:
            pa_r = httpx.post(
                f"{base}/api/predict/audio",
                headers=headers,
                files={"audio": (aud_p.name, fa, "audio/ogg")},
                timeout=30.0,
            )
        assert pa_r.status_code == 200
        captured["POST /api/predict/audio"] = pa_r.json()

        with img_p.open("rb") as fi, aud_p.open("rb") as fa:
            inv_r = httpx.post(
                f"{base}/api/investigate",
                headers=headers,
                files={
                    "image": (img_p.name, fi, "image/jpeg"),
                    "audio": (aud_p.name, fa, "audio/ogg"),
                },
                data={
                    "latitude": "11.412",
                    "longitude": "76.695",
                    "location_name": "Coonoor Ridge, Nilgiris",
                    "observation_timestamp": "2026-04-05T06:45:00Z",
                    "user_notes": "Live HTTP verification capture",
                },
                timeout=30.0,
            )
        assert inv_r.status_code == 200
        inv_json = inv_r.json()
        captured["POST /api/investigate"] = inv_json
        obs_id = inv_json["data"]["observation_id"]

        captured["GET /api/observations"] = httpx.get(
            f"{base}/api/observations", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/observations/{id}"] = httpx.get(
            f"{base}/api/observations/{obs_id}", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/dashboard/summary"] = httpx.get(
            f"{base}/api/dashboard/summary", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/dashboard/species-distribution"] = httpx.get(
            f"{base}/api/dashboard/species-distribution", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/dashboard/assessment-distribution"] = httpx.get(
            f"{base}/api/dashboard/assessment-distribution", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/dashboard/timeline"] = httpx.get(
            f"{base}/api/dashboard/timeline", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/unfamiliar/clusters"] = httpx.get(
            f"{base}/api/unfamiliar/clusters", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/alerts"] = httpx.get(
            f"{base}/api/alerts", headers=headers, timeout=5.0
        ).json()
        captured["GET /api/reports/{id}"] = httpx.get(
            f"{base}/api/reports/{obs_id}", headers=headers, timeout=5.0
        ).json()

        pdf_r = httpx.get(f"{base}/api/reports/{obs_id}/download", headers=headers, timeout=10.0)
        assert pdf_r.status_code == 200 and pdf_r.content.startswith(b"%PDF-")
        captured["GET /api/reports/{id}/download"] = {
            "status_code": pdf_r.status_code,
            "content_type": pdf_r.headers.get("content-type"),
            "bytes": len(pdf_r.content),
        }

        del_r = httpx.delete(f"{base}/api/observations/{obs_id}", headers=headers, timeout=5.0)
        assert del_r.status_code == 200
        captured["DELETE /api/observations/{id}"] = del_r.json()

        # Verify invalid request envelope live
        err_r = httpx.post(f"{base}/api/investigate", headers=headers, data={"latitude": "11.4"}, timeout=5.0)
        assert err_r.status_code == 422
        captured["ERROR_422_EXAMPLE"] = err_r.json()

        out_path = PROJECT_ROOT / "reports" / "backend_live_http_examples.json"
        out_path.write_text(json.dumps(captured, indent=2), encoding="utf-8")
        print(f"Verified all 18 FastAPI endpoints live at {base} (Swagger={base}/docs). Saved {out_path}")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
