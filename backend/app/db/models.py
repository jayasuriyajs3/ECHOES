"""SQLAlchemy 2.x database models for ECHOES observations, predictions, ecology, clusters & alerts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base SQLAlchemy declarative class."""


class ObservationRecord(Base):
    """Primary wildlife observation record scoped by demonstration session_id."""

    __tablename__ = "observations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)

    modality: Mapped[str] = mapped_column(String(32), index=True, nullable=False)  # image | audio | multimodal
    image_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    audio_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    image_sha256: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    audio_sha256: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    image_phash: Mapped[str | None] = mapped_column(String(32), nullable=True)
    evidence_fingerprint: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    duplicate_of_observation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    duplication_status: Mapped[str] = mapped_column(String(32), default="unverified", nullable=False)
    is_independent_evidence: Mapped[bool] = mapped_column(Boolean, default=True, index=True, nullable=False)

    __table_args__ = (
        Index(
            "ix_obs_session_unique_fingerprint",
            "session_id",
            "evidence_fingerprint",
            unique=True,
            sqlite_where=text("is_independent_evidence = 1 AND evidence_fingerprint IS NOT NULL"),
            postgresql_where=text("is_independent_evidence = true AND evidence_fingerprint IS NOT NULL"),
        ),
    )

    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    observation_timestamp: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    assessment: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    candidate_species: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    common_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    scientific_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    uncertainty_entropy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    uncertainty_margin: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    evidence_agreement: Mapped[str] = mapped_column(String(64), nullable=False)
    investigation_priority: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    processing_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    recommended_action: Mapped[str] = mapped_column(String(128), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_source: Mapped[str] = mapped_column(String(64), nullable=False)
    provenance_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    warnings_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    predictions: Mapped[list["PredictionRecord"]] = relationship(
        back_populates="observation", cascade="all, delete-orphan"
    )
    ecology: Mapped["EcologicalAssessmentRecord | None"] = relationship(
        back_populates="observation", cascade="all, delete-orphan", uselist=False
    )
    investigation: Mapped["InvestigationResultRecord | None"] = relationship(
        back_populates="observation", cascade="all, delete-orphan", uselist=False
    )
    alerts: Mapped[list["AlertRecord"]] = relationship(
        back_populates="observation", cascade="all, delete-orphan"
    )


class PredictionRecord(Base):
    """Per-modality prediction details & optional embedding for unfamiliar clustering."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("observations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    predicted_species: Mapped[str | None] = mapped_column(String(32), nullable=True)
    calibrated_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    margin: Mapped[float | None] = mapped_column(Float, nullable=True)
    entropy: Mapped[float | None] = mapped_column(Float, nullable=True)
    prototype_cosine_distance: Mapped[float | None] = mapped_column(Float, nullable=True)
    open_set_assessment: Mapped[str] = mapped_column(String(48), nullable=False)
    novelty_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    top3_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    quality_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    audio_segment_stats_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    observation: Mapped[ObservationRecord] = relationship(back_populates="predictions")


class EcologicalAssessmentRecord(Base):
    """Stored GBIF ecological plausibility lookup associated with an observation."""

    __tablename__ = "ecological_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("observations.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    species_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    interpretation: Mapped[str] = mapped_column(String(48), nullable=False)
    geographic_support: Mapped[str] = mapped_column(String(48), nullable=False)
    seasonal_support: Mapped[str] = mapped_column(String(48), nullable=False)
    elevation_compatibility: Mapped[str] = mapped_column(String(48), nullable=False)
    habitat_support: Mapped[str] = mapped_column(String(48), nullable=False)
    reference_sample_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    details_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)

    observation: Mapped[ObservationRecord] = relationship(back_populates="ecology")


class InvestigationResultRecord(Base):
    """Full canonical InvestigationResult JSON stored per observation for retrieval & PDF rendering."""

    __tablename__ = "investigation_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("observations.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    result_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    observation: Mapped[ObservationRecord] = relationship(back_populates="investigation")


class UnfamiliarClusterRecord(Base):
    """Session-scoped cluster summaries for potentially unfamiliar observations."""

    __tablename__ = "unfamiliar_clusters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    cluster_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    num_related_observations: Mapped[int] = mapped_column(Integer, nullable=False)
    is_recurring_group: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    mean_cosine_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    min_pairwise_cosine_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    representative_observation_id: Mapped[str] = mapped_column(String(64), nullable=False)
    observation_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    timestamps_json: Mapped[str] = mapped_column(Text, nullable=False)
    similarity_evidence: Mapped[str] = mapped_column(Text, nullable=False)
    investigation_recommendation: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class AlertRecord(Base):
    """High/Critical investigation alerts generated automatically by real inference outcomes."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    observation_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("observations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    priority: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    assessment: Mapped[str] = mapped_column(String(48), nullable=False)
    candidate_species: Mapped[str | None] = mapped_column(String(32), nullable=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    is_acknowledged: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)

    observation: Mapped[ObservationRecord] = relationship(back_populates="alerts")
