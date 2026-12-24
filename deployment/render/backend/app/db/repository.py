"""Session-scoped CRUD, clustering updates, alerts & dashboard aggregations."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from backend.app.db.models import (
    AlertRecord,
    EcologicalAssessmentRecord,
    InvestigationResultRecord,
    ObservationRecord,
    PredictionRecord,
    UnfamiliarClusterRecord,
)
from echoes.clustering.unfamiliar import cluster_unfamiliar_observations
from echoes.investigation.schemas import InvestigationResult, UnfamiliarObservationItem


def save_investigation_result(
    db: Session,
    *,
    session_id: str,
    result: InvestigationResult,
    modality_label: str,
    image_filename: str | None,
    audio_filename: str | None,
    latitude: float | None,
    longitude: float | None,
    location_name: str | None,
    observation_timestamp: str | None,
    user_notes: str | None,
    processing_time_ms: float,
) -> ObservationRecord:
    """Persist full investigation trace, per-modality predictions, ecology, alerts & clusters."""
    obs = ObservationRecord(
        id=result.observation_id,
        session_id=session_id,
        modality=modality_label,
        image_filename=image_filename,
        audio_filename=audio_filename,
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
        observation_timestamp=observation_timestamp,
        user_notes=user_notes,
        assessment=result.assessment,
        candidate_species=result.candidate_species,
        common_name=result.common_name,
        scientific_name=result.scientific_name,
        confidence=float(result.confidence),
        uncertainty_entropy=float(result.uncertainty_entropy),
        uncertainty_margin=float(result.uncertainty_margin),
        evidence_agreement=result.evidence_agreement,
        investigation_priority=result.investigation_priority,
        processing_time_ms=round(float(processing_time_ms), 2),
        recommended_action=result.recommended_next_action,
        explanation=result.explanation,
        explanation_source=result.explanation_source,
        provenance_json=json.dumps(result.model_and_threshold_provenance),
        warnings_json=json.dumps(result.warnings),
    )
    db.add(obs)

    for ev, os_dec in (
        (result.image_evidence, result.image_open_set),
        (result.audio_evidence, result.audio_open_set),
    ):
        if ev is not None:
            # Store embedding only when potentially unfamiliar (for session clustering) so DB stays compact
            store_emb = (
                json.dumps(ev.embedding)
                if (ev.embedding is not None and (os_dec is not None and os_dec.assessment == "POTENTIALLY_UNFAMILIAR"))
                else None
            )
            pred_row = PredictionRecord(
                observation_id=result.observation_id,
                modality=ev.modality,
                status=ev.status,
                predicted_species=ev.predicted_species,
                calibrated_confidence=ev.calibrated_confidence,
                raw_confidence=ev.raw_confidence,
                margin=ev.margin_top1_vs_top2,
                entropy=ev.entropy,
                prototype_cosine_distance=ev.prototype_cosine_distance,
                open_set_assessment=os_dec.assessment if os_dec else "INSUFFICIENT_EVIDENCE",
                novelty_score=float(os_dec.novelty_score) if os_dec else 0.0,
                top3_json=json.dumps([t.model_dump() for t in ev.top3_predictions]),
                quality_json=json.dumps(ev.quality.model_dump()),
                audio_segment_stats_json=(
                    json.dumps(ev.audio_segment_stats.model_dump()) if ev.audio_segment_stats is not None else None
                ),
                embedding_json=store_emb,
                latency_ms=float(ev.latency_ms or 0.0),
            )
            db.add(pred_row)

    if result.ecological_plausibility is not None:
        eco = result.ecological_plausibility
        db.add(
            EcologicalAssessmentRecord(
                observation_id=result.observation_id,
                species_code=eco.species_code,
                interpretation=eco.interpretation,
                geographic_support=eco.geographic_support,
                seasonal_support=eco.seasonal_support,
                elevation_compatibility=eco.elevation_compatibility,
                habitat_support=eco.habitat_support,
                reference_sample_size=int(eco.reference_sample_size),
                details_json=json.dumps(eco.model_dump()),
            )
        )

    # Strip large raw embedding vectors inside stored canonical JSON while preserving clustering vectors in PredictionRecord
    canonical_copy = result.model_copy(deep=True)
    if canonical_copy.image_evidence is not None:
        canonical_copy.image_evidence.embedding = None
    if canonical_copy.audio_evidence is not None:
        canonical_copy.audio_evidence.embedding = None
    db.add(
        InvestigationResultRecord(
            observation_id=result.observation_id,
            result_json=canonical_copy.model_dump_json(),
        )
    )

    if result.investigation_priority in {"HIGH", "CRITICAL"} or result.assessment == "POTENTIALLY_UNFAMILIAR":
        db.add(
            AlertRecord(
                observation_id=result.observation_id,
                session_id=session_id,
                priority=result.investigation_priority,
                assessment=result.assessment,
                candidate_species=result.candidate_species,
                title=f"{result.investigation_priority}: {result.assessment} ({result.common_name or result.candidate_species or 'Unresolved'})",
                message=result.explanation[:500],
            )
        )

    db.commit()
    db.refresh(obs)

    # Recompute session-scoped unfamiliar clusters whenever unfamiliar observations exist
    if result.assessment == "POTENTIALLY_UNFAMILIAR":
        recompute_session_unfamiliar_clusters(db, session_id)

    return obs


def recompute_session_unfamiliar_clusters(db: Session, session_id: str) -> list[UnfamiliarClusterRecord]:
    """Re-cluster all POTENTIALLY_UNFAMILIAR observations belonging to a single session_id."""
    db.query(UnfamiliarClusterRecord).filter(UnfamiliarClusterRecord.session_id == session_id).delete()

    stmt = (
        select(PredictionRecord, ObservationRecord.observation_timestamp, ObservationRecord.created_at)
        .join(ObservationRecord, PredictionRecord.observation_id == ObservationRecord.id)
        .where(
            ObservationRecord.session_id == session_id,
            PredictionRecord.open_set_assessment == "POTENTIALLY_UNFAMILIAR",
            PredictionRecord.embedding_json.is_not(None),
        )
    )
    rows = db.execute(stmt).all()
    items: list[UnfamiliarObservationItem] = []
    for pred_rec, obs_ts, created_at in rows:
        emb = json.loads(pred_rec.embedding_json)  # type: ignore[arg-type]
        ts = obs_ts or (created_at.isoformat() if created_at else None)
        items.append(
            UnfamiliarObservationItem(
                observation_id=pred_rec.observation_id,
                modality=pred_rec.modality,  # type: ignore[arg-type]
                embedding=emb,
                timestamp=ts,
                predicted_known_nearest=pred_rec.predicted_species,
                novelty_score=pred_rec.novelty_score,
            )
        )

    cluster_summaries = cluster_unfamiliar_observations(items)
    saved: list[UnfamiliarClusterRecord] = []
    for cs in cluster_summaries:
        rec = UnfamiliarClusterRecord(
            session_id=session_id,
            cluster_id=cs.cluster_id,
            modality=cs.modality,
            num_related_observations=cs.num_related_observations,
            is_recurring_group=cs.is_recurring_group,
            mean_cosine_similarity=cs.mean_cosine_similarity,
            min_pairwise_cosine_similarity=cs.min_pairwise_cosine_similarity,
            representative_observation_id=cs.representative_observation_id,
            observation_ids_json=json.dumps(cs.observation_ids),
            timestamps_json=json.dumps(cs.timestamps),
            similarity_evidence=cs.similarity_evidence,
            investigation_recommendation=cs.investigation_recommendation,
        )
        db.add(rec)
        saved.append(rec)
    db.commit()
    return saved


def list_observations(
    db: Session,
    *,
    session_id: str,
    assessment: str | None = None,
    species: str | None = None,
    modality: str | None = None,
    priority: str | None = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[ObservationRecord], int]:
    """Query filtered, sorted, paginated observations strictly for one session_id."""
    filters = [ObservationRecord.session_id == session_id]
    if assessment:
        filters.append(ObservationRecord.assessment == assessment)
    if species:
        filters.append(ObservationRecord.candidate_species == species)
    if modality:
        filters.append(ObservationRecord.modality == modality)
    if priority:
        filters.append(ObservationRecord.investigation_priority == priority)

    total = int(db.scalar(select(func.count()).select_from(ObservationRecord).where(*filters)) or 0)

    sort_col_map = {
        "created_at": ObservationRecord.created_at,
        "confidence": ObservationRecord.confidence,
        "assessment": ObservationRecord.assessment,
        "priority": ObservationRecord.investigation_priority,
        "processing_time_ms": ObservationRecord.processing_time_ms,
    }
    col = sort_col_map.get(sort_by, ObservationRecord.created_at)
    order_fn = desc if sort_order.lower() == "desc" else asc

    stmt = select(ObservationRecord).where(*filters).order_by(order_fn(col)).offset(offset).limit(limit)
    rows = list(db.scalars(stmt).all())
    return rows, total


def get_observation_detail(
    db: Session, *, session_id: str, observation_id: str
) -> tuple[ObservationRecord | None, dict[str, Any] | None]:
    obs = db.scalar(
        select(ObservationRecord).where(
            ObservationRecord.id == observation_id,
            ObservationRecord.session_id == session_id,
        )
    )
    if obs is None:
        return None, None
    inv = db.scalar(select(InvestigationResultRecord).where(InvestigationResultRecord.observation_id == observation_id))
    payload = json.loads(inv.result_json) if inv is not None else None
    return obs, payload


def delete_observation(db: Session, *, session_id: str, observation_id: str) -> bool:
    obs = db.scalar(
        select(ObservationRecord).where(
            ObservationRecord.id == observation_id,
            ObservationRecord.session_id == session_id,
        )
    )
    if obs is None:
        return False
    was_unfam = obs.assessment == "POTENTIALLY_UNFAMILIAR"
    db.delete(obs)
    db.commit()
    if was_unfam:
        recompute_session_unfamiliar_clusters(db, session_id)
    return True


def compute_dashboard_summary(db: Session, *, session_id: str) -> dict[str, Any]:
    """Compute strictly DB-backed dashboard statistics with honest empty states."""
    base_filter = ObservationRecord.session_id == session_id
    total = int(db.scalar(select(func.count()).select_from(ObservationRecord).where(base_filter)) or 0)
    if total == 0:
        return {
            "total_observations": 0,
            "known_observations": 0,
            "potentially_unfamiliar_observations": 0,
            "ambiguous_observations": 0,
            "noise_observations": 0,
            "insufficient_evidence_observations": 0,
            "high_priority_investigations": 0,
            "unfamiliar_clusters_count": 0,
            "recurring_unfamiliar_clusters_count": 0,
            "active_alerts_count": 0,
            "average_inference_time_ms": 0.0,
            "modality_usage": {"image_only": 0, "audio_only": 0, "multimodal": 0},
        }

    assess_counts = dict(
        db.execute(
            select(ObservationRecord.assessment, func.count())
            .where(base_filter)
            .group_by(ObservationRecord.assessment)
        ).all()
    )
    mod_counts = dict(
        db.execute(
            select(ObservationRecord.modality, func.count())
            .where(base_filter)
            .group_by(ObservationRecord.modality)
        ).all()
    )
    high_pri = int(
        db.scalar(
            select(func.count())
            .select_from(ObservationRecord)
            .where(base_filter, ObservationRecord.investigation_priority.in_(["HIGH", "CRITICAL"]))
        )
        or 0
    )
    avg_ms = float(
        db.scalar(select(func.avg(ObservationRecord.processing_time_ms)).where(base_filter)) or 0.0
    )
    cluster_cnt = int(
        db.scalar(
            select(func.count())
            .select_from(UnfamiliarClusterRecord)
            .where(UnfamiliarClusterRecord.session_id == session_id)
        )
        or 0
    )
    recurring_cnt = int(
        db.scalar(
            select(func.count())
            .select_from(UnfamiliarClusterRecord)
            .where(
                UnfamiliarClusterRecord.session_id == session_id,
                UnfamiliarClusterRecord.is_recurring_group.is_(True),
            )
        )
        or 0
    )
    alerts_cnt = int(
        db.scalar(
            select(func.count())
            .select_from(AlertRecord)
            .where(AlertRecord.session_id == session_id, AlertRecord.is_acknowledged.is_(False))
        )
        or 0
    )
    return {
        "total_observations": total,
        "known_observations": int(assess_counts.get("KNOWN", 0)),
        "potentially_unfamiliar_observations": int(assess_counts.get("POTENTIALLY_UNFAMILIAR", 0)),
        "ambiguous_observations": int(assess_counts.get("AMBIGUOUS", 0)),
        "noise_observations": int(assess_counts.get("NOISE", 0)),
        "insufficient_evidence_observations": int(assess_counts.get("INSUFFICIENT_EVIDENCE", 0)),
        "high_priority_investigations": high_pri,
        "unfamiliar_clusters_count": cluster_cnt,
        "recurring_unfamiliar_clusters_count": recurring_cnt,
        "active_alerts_count": alerts_cnt,
        "average_inference_time_ms": round(avg_ms, 2),
        "modality_usage": {
            "image_only": int(mod_counts.get("image", 0)),
            "audio_only": int(mod_counts.get("audio", 0)),
            "multimodal": int(mod_counts.get("multimodal", 0)),
        },
    }


def compute_species_distribution(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    stmt = (
        select(
            ObservationRecord.candidate_species,
            ObservationRecord.common_name,
            ObservationRecord.scientific_name,
            func.count().label("count"),
            func.avg(ObservationRecord.confidence).label("mean_confidence"),
        )
        .where(
            ObservationRecord.session_id == session_id,
            ObservationRecord.candidate_species.is_not(None),
        )
        .group_by(
            ObservationRecord.candidate_species,
            ObservationRecord.common_name,
            ObservationRecord.scientific_name,
        )
        .order_by(desc("count"))
    )
    rows = db.execute(stmt).all()
    return [
        {
            "species_code": r[0],
            "common_name": r[1] or r[0],
            "scientific_name": r[2] or "",
            "count": int(r[3]),
            "mean_confidence": round(float(r[4] or 0.0), 4),
        }
        for r in rows
    ]


def compute_assessment_distribution(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    rows = db.execute(
        select(ObservationRecord.assessment, func.count().label("count"))
        .where(ObservationRecord.session_id == session_id)
        .group_by(ObservationRecord.assessment)
        .order_by(desc("count"))
    ).all()
    return [{"assessment": r[0], "count": int(r[1])} for r in rows]


def compute_daily_timeline(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    rows = list(
        db.scalars(
            select(ObservationRecord)
            .where(ObservationRecord.session_id == session_id)
            .order_by(asc(ObservationRecord.created_at))
        ).all()
    )
    by_day: dict[str, dict[str, Any]] = {}
    for obs in rows:
        day = obs.created_at.strftime("%Y-%m-%d")
        bucket = by_day.setdefault(
            day,
            {
                "date": day,
                "total": 0,
                "known": 0,
                "potentially_unfamiliar": 0,
                "ambiguous": 0,
                "noise": 0,
                "insufficient_evidence": 0,
            },
        )
        bucket["total"] += 1
        key = obs.assessment.lower()
        if key in bucket:
            bucket[key] += 1
    return list(by_day.values())
