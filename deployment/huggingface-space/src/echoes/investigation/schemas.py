"""Pydantic v2 request, evidence, clustering, and investigation schemas for FastAPI readiness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


AssessmentCategory = Literal[
    "KNOWN",
    "AMBIGUOUS",
    "POTENTIALLY_UNFAMILIAR",
    "NOISE",
    "INSUFFICIENT_EVIDENCE",
]

PriorityLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class SpeciesPrediction(BaseModel):
    """Single candidate prediction entry inside top-k outputs."""

    species_code: str
    common_name: str
    scientific_name: str
    calibrated_prob: float = Field(ge=0.0, le=1.0)
    raw_prob: float = Field(ge=0.0, le=1.0)


class QualityReport(BaseModel):
    """Signal quality diagnostics reused from Phase 3D QA pipeline."""

    decoding_status: str = "OK"
    severity: Literal["OK", "CAUTION", "POOR", "CORRUPTED"] = "OK"
    flags: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class AudioSegmentStats(BaseModel):
    """MIL segment-level breakdown for an audio recording."""

    total_segments: int = 0
    usable_non_silent_segments: int = 0
    silent_segments: int = 0
    segment_agreement_ratio: float = 1.0
    segment_disagreement_score: float = 0.0
    segment_mean_entropy: float = 0.0
    segment_unique_top1_classes: int = 1
    has_segment_disagreement: bool = False


class ModalityPrediction(BaseModel):
    """Calibrated unimodal prediction + feature embedding summary."""

    modality: Literal["image", "audio"]
    status: Literal["OK", "MISSING", "ERROR"] = "OK"
    source_path: str | None = None
    predicted_species: str | None = None
    common_name: str | None = None
    scientific_name: str | None = None
    top3_predictions: list[SpeciesPrediction] = Field(default_factory=list)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    margin_top1_vs_top2: float | None = Field(default=None, ge=0.0, le=1.0)
    entropy: float | None = Field(default=None, ge=0.0)
    normalized_entropy: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_logits: list[float] | None = None
    embedding_dim: int | None = None
    embedding: list[float] | None = None
    nearest_prototype_species: str | None = None
    max_prototype_cosine_similarity: float | None = None
    prototype_cosine_distance: float | None = None
    predicted_class_cosine_distance: float | None = None
    audio_segment_stats: AudioSegmentStats | None = None
    quality: QualityReport = Field(default_factory=QualityReport)
    temperature_used: float | None = None
    latency_ms: float | None = None
    checkpoint_path: str | None = None
    error_message: str | None = None


class OpenSetDecision(BaseModel):
    """Phase 5 calibrated open-set classification output."""

    modality: Literal["image", "audio"]
    assessment: AssessmentCategory
    novelty_score: float = Field(ge=0.0)
    confidence_uncertainty: float = Field(ge=0.0, le=1.0)
    entropy_component: float = Field(ge=0.0, le=1.0)
    prototype_distance_component: float = Field(ge=0.0)
    calibrated_confidence: float = Field(ge=0.0, le=1.0)
    margin_top1_vs_top2: float = Field(ge=0.0, le=1.0)
    prototype_cosine_distance: float = Field(ge=0.0)
    thresholds_used: dict[str, Any] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


class EcologicalSummary(BaseModel):
    """Structured output of GBIF preliminary ecological plausibility lookup."""

    species_code: str | None = None
    interpretation: str = "INSUFFICIENT_EVIDENCE"
    geographic_support: str = "INSUFFICIENT_EVIDENCE"
    seasonal_support: str = "INSUFFICIENT_EVIDENCE"
    elevation_compatibility: str = "NOT_PROVIDED"
    habitat_support: str = "NOT_PROVIDED"
    reference_sample_size: int = 0
    data_completeness: dict[str, float] = Field(default_factory=dict)
    supporting_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class FusionDecision(BaseModel):
    """Quality-aware decision fusion summary across modalities and ecology."""

    assessment: AssessmentCategory
    candidate_species: str | None = None
    common_name: str | None = None
    scientific_name: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_entropy: float = Field(ge=0.0)
    uncertainty_margin: float = Field(ge=0.0, le=1.0)
    evidence_agreement: str
    modalities_present: list[Literal["image", "audio"]] = Field(default_factory=list)
    modalities_missing: list[Literal["image", "audio"]] = Field(default_factory=list)
    fusion_notes: list[str] = Field(default_factory=list)


class ObservationRequest(BaseModel):
    """Backend-ready investigation payload accepting local image and/or audio paths."""

    observation_id: str | None = None
    image_path: str | None = None
    audio_path: str | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    observation_date: str | None = None
    month: int | None = Field(default=None, ge=1, le=12)
    elevation: float | None = None
    habitat: str | None = None
    include_embeddings: bool = False


class InvestigationResult(BaseModel):
    """Complete Phase 6 wildlife investigation response schema."""

    observation_id: str
    assessment: AssessmentCategory
    candidate_species: str | None = None
    common_name: str | None = None
    scientific_name: str | None = None
    top3_per_modality: dict[str, list[SpeciesPrediction]] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_entropy: float = Field(ge=0.0)
    uncertainty_margin: float = Field(ge=0.0, le=1.0)
    image_evidence: ModalityPrediction | None = None
    audio_evidence: ModalityPrediction | None = None
    image_open_set: OpenSetDecision | None = None
    audio_open_set: OpenSetDecision | None = None
    ecological_plausibility: EcologicalSummary | None = None
    evidence_agreement: str
    investigation_priority: PriorityLevel
    explanation: str
    explanation_source: str = "deterministic_evidence_engine_v1"
    recommended_next_action: str
    model_and_threshold_provenance: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class UnfamiliarObservationItem(BaseModel):
    """Single potentially unfamiliar observation input for clustering."""

    observation_id: str
    modality: Literal["image", "audio"]
    embedding: list[float]
    timestamp: str | None = None
    predicted_known_nearest: str | None = None
    novelty_score: float | None = None


class UnfamiliarClusterSummary(BaseModel):
    """Cluster summary for recurring unfamiliar wildlife signals."""

    cluster_id: str
    modality: Literal["image", "audio"]
    num_related_observations: int = Field(ge=1)
    is_recurring_group: bool = False
    mean_cosine_similarity: float
    min_pairwise_cosine_similarity: float
    observation_ids: list[str]
    representative_observation_id: str
    timestamps: list[str | None] = Field(default_factory=list)
    similarity_evidence: str
    investigation_recommendation: str
