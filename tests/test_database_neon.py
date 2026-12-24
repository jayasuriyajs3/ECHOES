"""Automated database configuration, URL normalization, pooling & fail-fast tests."""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import SQLAlchemyError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.app.config import BackendSettings
from backend.app.db.database import DatabaseManager, normalize_database_url, redact_database_url
from backend.app.main import create_app


def test_normalize_database_url_and_ssl_preservation() -> None:
    u1 = "postgresql://alice:s3cr3t@ep-test-pooler.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    n1 = normalize_database_url(u1)
    assert n1.startswith("postgresql+psycopg://")
    assert "sslmode=require" in n1
    assert "channel_binding=require" in n1
    redacted = redact_database_url(n1)
    assert "s3cr3t" not in redacted
    assert "alice" not in redacted
    assert "ep-test-pooler.aws.neon.tech/neondb" in redacted

    u2 = "postgres://bob:pw@db.example.com:5432/echoes"
    n2 = normalize_database_url(u2)
    assert n2.startswith("postgresql+psycopg://")
    assert "sslmode=require" in n2

    u3 = "sqlite:///data/echoes.db"
    assert normalize_database_url(u3) == u3


def test_postgresql_pooling_settings_and_fail_fast_no_sqlite_fallback() -> None:
    bad_pg = "postgresql://user:badpass@127.0.0.1:59999/nonexistent?sslmode=disable&connect_timeout=1"
    mgr = DatabaseManager(bad_pg)
    assert mgr.backend_name == "postgresql"
    assert mgr.engine.pool.size() == 3
    assert "badpass" not in mgr.redacted_target

    # Must raise explicitly rather than silently falling back to SQLite
    with pytest.raises(SQLAlchemyError):
        mgr.init_db()
    mgr.engine.dispose()


def test_isolated_sqlite_fallback_when_database_url_absent(tmp_path: Path) -> None:
    settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url="",
        preload_models_on_startup=True,
    )
    # Default sqlite path falls back cleanly when database_url is empty
    assert settings.resolved_database_url.startswith("sqlite:///")

    iso_settings = BackendSettings(
        project_root=PROJECT_ROOT,
        device="cpu",
        database_url=f"sqlite:///{(tmp_path / 'isolated.db').as_posix()}",
        preload_models_on_startup=True,
    )
    app = create_app(settings_override=iso_settings)
    with TestClient(app) as tc:
        r = tc.get("/api/ready")
        assert r.status_code == 200
        assert r.json()["data"]["database_backend"] == "sqlite"
        assert r.json()["data"]["database_connected"] is True
