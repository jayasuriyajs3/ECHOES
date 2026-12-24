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
from backend.app.services.presentation import build_alert_title
from backend.app.services.validation import phash_hamming_distance
from echoes.clustering.unfamiliar import cluster_unfamiliar_observations
from echoes.investigation.schemas import InvestigationResult, UnfamiliarObservationItem


def find_exact_duplicate_observation(
    db: Session,
    *,
    session_id: str,
    evidence_fingerprint: str | None,
) -> tuple[ObservationRecord | None, dict[str, Any] | None]:
    """Return existing independent observation matching evidence_fingerprint inside one session."""
    if not evidence_fingerprint:
        return None, None
    obs = db.scalar(
        select(ObservationRecord).where(
            ObservationRecord.session_id == session_id,
            ObservationRecord.evidence_fingerprint == evidence_fingerprint,
            ObservationRecord.is_independent_evidence.is_(True),
        )
    )
    if obs is None:
        return None, None
    inv = db.scalar(select(InvestigationResultRecord).where(InvestigationResultRecord.observation_id == obs.id))
    payload = json.loads(inv.result_json) if inv is not None else None
    return obs, payload


def find_partial_media_reuse(
    db: Session,
    *,
    session_id: str,
    image_sha256: str | None,
    audio_sha256: str | None,
) -> dict[str, str]:
    """Identify whether uploaded image or audio SHA-256 already exists in the current session."""
    reused: dict[str, str] = {}
    if image_sha256:
        obs_id = db.scalar(
            select(ObservationRecord.id)
            .where(
                ObservationRecord.session_id == session_id,
                ObservationRecord.image_sha256 == image_sha256,
                ObservationRecord.is_independent_evidence.is_(True),
            )
            .limit(1)
        )
        if obs_id:
            reused["image"] = str(obs_id)
    if audio_sha256:
        obs_id = db.scalar(
            select(ObservationRecord.id)
            .where(
                ObservationRecord.session_id == session_id,
                ObservationRecord.audio_sha256 == audio_sha256,
                ObservationRecord.is_independent_evidence.is_(True),
            )
            .limit(1)
        )
        if obs_id:
            reused["audio"] = str(obs_id)
    return reused


def find_near_duplicate_image(
    db: Session,
    *,
    session_id: str,
    image_phash: str | None,
    image_sha256: str | None,
    max_hamming: int = 4,
) -> dict[str, Any] | None:
    """Detect resized/recompressed near-duplicate image uploads inside the current session."""
    if not image_phash:
        return None
    rows = db.execute(
        select(ObservationRecord.id, ObservationRecord.image_phash, ObservationRecord.image_sha256)
        .where(
            ObservationRecord.session_id == session_id,
            ObservationRecord.is_independent_evidence.is_(True),
            ObservationRecord.image_phash.is_not(None),
        )
        .order_by(desc(ObservationRecord.created_at))
        .limit(100)
    ).all()
    for obs_id, prev_phash, prev_sha in rows:
        if image_sha256 and prev_sha == image_sha256:
            continue
        dist = phash_hamming_distance(image_phash, prev_phash)
        if dist is not None and dist <= max_hamming:
            return {"matching_observation_id": str(obs_id), "hamming_distance": int(dist)}
    return None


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
    image_sha256: str | None = None,
    audio_sha256: str | None = None,
    image_phash: str | None = None,
    evidence_fingerprint: str | None = None,
    is_duplicate: bool = False,
    duplicate_of_observation_id: str | None = None,
    duplication_status: str = "unique",
    is_independent_evidence: bool = True,
) -> ObservationRecord:
    """Persist full investigation trace, per-modality predictions, ecology, alerts & clusters."""
    obs = ObservationRecord(
        id=result.observation_id,
        session_id=session_id,
        modality=modality_label,
        image_filename=image_filename,
        audio_filename=audio_filename,
        image_sha256=image_sha256,
        audio_sha256=audio_sha256,
        image_phash=image_phash,
        evidence_fingerprint=evidence_fingerprint,
        is_duplicate=is_duplicate,
        duplicate_of_observation_id=duplicate_of_observation_id,
        duplication_status=duplication_status,
        is_independent_evidence=is_independent_evidence,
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

    if is_independent_evidence and (
        result.investigation_priority in {"HIGH", "CRITICAL"} or result.assessment == "POTENTIALLY_UNFAMILIAR"
    ):
        db.add(
            AlertRecord(
                observation_id=result.observation_id,
                session_id=session_id,
                priority=result.investigation_priority,
                assessment=result.assessment,
                candidate_species=result.candidate_species,
                title=build_alert_title(
                    result.investigation_priority,
                    result.assessment,
                    result.common_name,
                    result.candidate_species,
                ),
                message=result.explanation[:500],
            )
        )

    db.commit()
    db.refresh(obs)

    # Recompute session-scoped unfamiliar clusters only for independent evidence
    if is_independent_evidence and result.assessment == "POTENTIALLY_UNFAMILIAR":
        recompute_session_unfamiliar_clusters(db, session_id)

    return obs


def recompute_session_unfamiliar_clusters(db: Session, session_id: str) -> list[UnfamiliarClusterRecord]:
    """Re-cluster independent POTENTIALLY_UNFAMILIAR observations belonging to a single session_id."""
    db.query(UnfamiliarClusterRecord).filter(UnfamiliarClusterRecord.session_id == session_id).delete()

    stmt = (
        select(
            PredictionRecord,
            ObservationRecord.observation_timestamp,
            ObservationRecord.created_at,
            ObservationRecord.image_sha256,
            ObservationRecord.audio_sha256,
        )
        .join(ObservationRecord, PredictionRecord.observation_id == ObservationRecord.id)
        .where(
            ObservationRecord.session_id == session_id,
            ObservationRecord.is_independent_evidence.is_(True),
            PredictionRecord.open_set_assessment == "POTENTIALLY_UNFAMILIAR",
            PredictionRecord.embedding_json.is_not(None),
        )
        .order_by(asc(ObservationRecord.created_at))
    )
    rows = db.execute(stmt).all()
    items: list[UnfamiliarObservationItem] = []
    seen_media_keys: set[tuple[str, str]] = set()
    for pred_rec, obs_ts, created_at, img_sha, aud_sha in rows:
        media_sha = img_sha if pred_rec.modality == "image" else aud_sha
        if media_sha:
            key = (str(pred_rec.modality), str(media_sha))
            if key in seen_media_keys:
                continue
            seen_media_keys.add(key)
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
    """Compute strictly DB-backed dashboard statistics separating duplicates and independent evidence."""
    session_filter = ObservationRecord.session_id == session_id
    total_investigations = int(
        db.scalar(select(func.count()).select_from(ObservationRecord).where(session_filter)) or 0
    )
    ind_filter = (ObservationRecord.session_id == session_id) & (ObservationRecord.is_independent_evidence.is_(True))
    independent_total = int(
        db.scalar(select(func.count()).select_from(ObservationRecord).where(ind_filter)) or 0
    )
    duplicate_count = int(
        db.scalar(
            select(func.count())
            .select_from(ObservationRecord)
            .where(session_filter, ObservationRecord.is_duplicate.is_(True))
        )
        or 0
    )
    if total_investigations == 0:
        return {
            "total_observations": 0,
            "total_investigations": 0,
            "independent_evidence_records": 0,
            "duplicate_submissions": 0,
            "known_observations": 0,
            "potentially_unfamiliar_observations": 0,
            "ambiguous_observations": 0,
            "noise_observations": 0,
            "insufficient_evidence_observations": 0,
            "high_priority_investigations": 0,
            "unfamiliar_clusters_count": 0,
            "recurring_unfamiliar_clusters_count": 0,
            "active_alerts_count": 0,
            "unique_known_species_count": 0,
            "uploaded_files_count": 0,
            "average_inference_time_ms": 0.0,
            "modality_usage": {"image_only": 0, "audio_only": 0, "multimodal": 0},
            "priority_distribution": {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
        }

    assess_counts = dict(
        db.execute(
            select(ObservationRecord.assessment, func.count())
            .where(ind_filter)
            .group_by(ObservationRecord.assessment)
        ).all()
    )
    mod_counts = dict(
        db.execute(
            select(ObservationRecord.modality, func.count())
            .where(ind_filter)
            .group_by(ObservationRecord.modality)
        ).all()
    )
    pri_counts = dict(
        db.execute(
            select(ObservationRecord.investigation_priority, func.count())
            .where(ind_filter)
            .group_by(ObservationRecord.investigation_priority)
        ).all()
    )
    high_pri = int(pri_counts.get("HIGH", 0)) + int(pri_counts.get("CRITICAL", 0))
    avg_ms = float(
        db.scalar(select(func.avg(ObservationRecord.processing_time_ms)).where(session_filter)) or 0.0
    )
    unique_known_sp = int(
        db.scalar(
            select(func.count(func.distinct(ObservationRecord.candidate_species)))
            .where(
                ind_filter,
                ObservationRecord.assessment == "KNOWN",
                ObservationRecord.candidate_species.is_not(None),
            )
        )
        or 0
    )
    img_only = int(mod_counts.get("image", 0))
    aud_only = int(mod_counts.get("audio", 0))
    mm_cnt = int(mod_counts.get("multimodal", 0))
    uploaded_files_count = img_only + aud_only + (2 * mm_cnt)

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
        "total_observations": independent_total,
        "total_investigations": total_investigations,
        "independent_evidence_records": independent_total,
        "duplicate_submissions": duplicate_count,
        "known_observations": int(assess_counts.get("KNOWN", 0)),
        "potentially_unfamiliar_observations": int(assess_counts.get("POTENTIALLY_UNFAMILIAR", 0)),
        "ambiguous_observations": int(assess_counts.get("AMBIGUOUS", 0)),
        "noise_observations": int(assess_counts.get("NOISE", 0)),
        "insufficient_evidence_observations": int(assess_counts.get("INSUFFICIENT_EVIDENCE", 0)),
        "high_priority_investigations": high_pri,
        "unfamiliar_clusters_count": cluster_cnt,
        "recurring_unfamiliar_clusters_count": recurring_cnt,
        "active_alerts_count": alerts_cnt,
        "unique_known_species_count": unique_known_sp,
        "uploaded_files_count": uploaded_files_count,
        "average_inference_time_ms": round(avg_ms, 2),
        "modality_usage": {
            "image_only": img_only,
            "audio_only": aud_only,
            "multimodal": mm_cnt,
        },
        "priority_distribution": {
            "LOW": int(pri_counts.get("LOW", 0)),
            "MEDIUM": int(pri_counts.get("MEDIUM", 0)),
            "HIGH": int(pri_counts.get("HIGH", 0)),
            "CRITICAL": int(pri_counts.get("CRITICAL", 0)),
        },
    }


def compute_species_distribution(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    """Count strictly KNOWN independent species observations (excludes noise, unfamiliar, ambiguous, duplicates)."""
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
            ObservationRecord.is_independent_evidence.is_(True),
            ObservationRecord.assessment == "KNOWN",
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


def compute_unfamiliar_reference_distribution(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    """Summarize independent POTENTIALLY_UNFAMILIAR observations by closest known reference (never confirmed IDs)."""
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
            ObservationRecord.is_independent_evidence.is_(True),
            ObservationRecord.assessment == "POTENTIALLY_UNFAMILIAR",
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
            "species_code": r[0] or "unresolved",
            "common_name": r[1] or r[0] or "Unresolved reference",
            "scientific_name": r[2] or "",
            "count": int(r[3]),
            "mean_confidence": round(float(r[4] or 0.0), 4),
        }
        for r in rows
    ]


def compute_priority_distribution(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    rows = dict(
        db.execute(
            select(ObservationRecord.investigation_priority, func.count())
            .where(
                ObservationRecord.session_id == session_id,
                ObservationRecord.is_independent_evidence.is_(True),
            )
            .group_by(ObservationRecord.investigation_priority)
        ).all()
    )
    return [
        {"priority": lvl, "count": int(rows.get(lvl, 0))}
        for lvl in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        if int(rows.get(lvl, 0)) > 0
    ]


def compute_assessment_distribution(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    rows = db.execute(
        select(ObservationRecord.assessment, func.count().label("count"))
        .where(
            ObservationRecord.session_id == session_id,
            ObservationRecord.is_independent_evidence.is_(True),
        )
        .group_by(ObservationRecord.assessment)
        .order_by(desc("count"))
    ).all()
    return [{"assessment": r[0], "count": int(r[1])} for r in rows]


def compute_daily_timeline(db: Session, *, session_id: str) -> list[dict[str, Any]]:
    rows = list(
        db.scalars(
            select(ObservationRecord)
            .where(
                ObservationRecord.session_id == session_id,
                ObservationRecord.is_independent_evidence.is_(True),
            )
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
