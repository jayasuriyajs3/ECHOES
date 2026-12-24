"""SQLAlchemy engine and session management supporting SQLite and Neon PostgreSQL."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import create_engine, event, text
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
        """Create missing tables safely (non-destructive) and fail fast if DB is unreachable."""
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=self.engine)

    def session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()
