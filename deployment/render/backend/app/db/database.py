"""SQLAlchemy engine and session management supporting SQLite and Neon PostgreSQL."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.db.models import Base


def normalize_database_url(database_url: str) -> str:
    """Normalize PostgreSQL URLs to psycopg v3 driver while preserving SSL & security params."""
    raw = database_url.strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Database URL cannot be empty when configured.")
    if raw.startswith("sqlite"):
        return raw

    if raw.startswith("postgres://"):
        raw = "postgresql+psycopg://" + raw[len("postgres://") :]
    elif raw.startswith("postgresql://"):
        raw = "postgresql+psycopg://" + raw[len("postgresql://") :]

    parsed = urlparse(raw)
    if parsed.scheme.startswith("postgresql+psycopg"):
        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        query_keys = {k.lower() for k, _ in query_pairs}
        host_low = (parsed.hostname or "").lower()
        if "sslmode" not in query_keys and host_low not in {"localhost", "127.0.0.1", "::1"}:
            query_pairs.append(("sslmode", "require"))
        return urlunparse(parsed._replace(query=urlencode(query_pairs)))

    return raw


def redact_database_url(database_url: str) -> str:
    """Return safe, credential-free representation for logging and health metadata."""
    if database_url.startswith("sqlite"):
        return database_url.split("?", 1)[0]
    parsed = urlparse(database_url)
    host = parsed.hostname or "unknown-host"
    port = f":{parsed.port}" if parsed.port else ""
    db_name = parsed.path.lstrip("/") or "default"
    return f"{parsed.scheme}://***@{host}{port}/{db_name}"


def build_engine(database_url: str) -> Engine:
    """Create SQLAlchemy engine tuned for SQLite locally or Neon PostgreSQL in production."""
    normalized = normalize_database_url(database_url)
    is_sqlite = normalized.startswith("sqlite")
    if is_sqlite:
        raw_path = normalized.replace("sqlite:///", "", 1)
        if raw_path and raw_path != ":memory:":
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            normalized,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

        return engine

    # Lightweight PostgreSQL pooling + pre-ping + 5m recycle for Neon serverless & Render Free (512 MB RAM)
    return create_engine(
        normalized,
        pool_size=3,
        max_overflow=2,
        pool_timeout=15,
        pool_recycle=300,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 10},
    )


class DatabaseManager:
    """Manages database initialization, connectivity verification, and scoped sessions."""

    def __init__(self, database_url: str) -> None:
        self.database_url = normalize_database_url(database_url)
        self.backend_name = "sqlite" if self.database_url.startswith("sqlite") else "postgresql"
        self.redacted_target = redact_database_url(self.database_url)
        self.engine = build_engine(self.database_url)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def init_db(self) -> None:
        """Create missing tables and apply non-destructive column/index migrations safely."""
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=self.engine)
        self._apply_non_destructive_migrations()

    def _apply_non_destructive_migrations(self) -> None:
        """Add nullable duplicate-detection columns/indexes to existing databases without data loss."""
        insp = inspect(self.engine)
        if not insp.has_table("observations"):
            return
        existing_cols = {c["name"] for c in insp.get_columns("observations")}
        is_sqlite = self.backend_name == "sqlite"
        bool_true = "1" if is_sqlite else "TRUE"
        bool_false = "0" if is_sqlite else "FALSE"

        column_ddls = [
            ("image_sha256", "VARCHAR(64)"),
            ("audio_sha256", "VARCHAR(64)"),
            ("image_phash", "VARCHAR(32)"),
            ("evidence_fingerprint", "VARCHAR(64)"),
            ("is_duplicate", f"BOOLEAN NOT NULL DEFAULT {bool_false}"),
            ("duplicate_of_observation_id", "VARCHAR(64)"),
            ("duplication_status", "VARCHAR(32) NOT NULL DEFAULT 'unverified'"),
            ("is_independent_evidence", f"BOOLEAN NOT NULL DEFAULT {bool_true}"),
        ]
        with self.engine.begin() as conn:
            for col_name, col_ddl in column_ddls:
                if col_name not in existing_cols:
                    conn.execute(text(f"ALTER TABLE observations ADD COLUMN {col_name} {col_ddl}"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_observations_image_sha256 ON observations (image_sha256)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_observations_audio_sha256 ON observations (audio_sha256)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_observations_evidence_fingerprint ON observations (evidence_fingerprint)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_observations_is_independent_evidence ON observations (is_independent_evidence)"))
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ix_obs_session_unique_fingerprint "
                    f"ON observations (session_id, evidence_fingerprint) "
                    f"WHERE is_independent_evidence = {bool_true} AND evidence_fingerprint IS NOT NULL"
                )
            )

    def session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()
