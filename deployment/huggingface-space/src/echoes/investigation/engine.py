"""Phase 6 investigation prioritization, action routing, and pluggable explanation engine."""

from __future__ import annotations

from typing import Protocol

from echoes.investigation.schemas import (
    EcologicalSummary,
    FusionDecision,
    InvestigationResult,
    ModalityPrediction,
    OpenSetDecision,
    PriorityLevel,
)


class ExplanationProvider(Protocol):
    """Protocol allowing deterministic fallback now and Adaption AI reasoning model later."""

    provider_name: str

    def explain(
        self,
        fusion: FusionDecision,
        priority: PriorityLevel,
        recommended_action: str,
        image_pred: ModalityPrediction | None,
        audio_pred: ModalityPrediction | None,
        image_open_set: OpenSetDecision | None,
        audio_open_set: OpenSetDecision | None,
        ecology: EcologicalSummary | None,
    ) -> str: ...


class DeterministicEvidenceExplainer:
    """Conservative, reproducible explanation generator backed strictly by observed metrics."""

    provider_name: str = "deterministic_evidence_engine_v1"

    def explain(
        self,
        fusion: FusionDecision,
        priority: PriorityLevel,
        recommended_action: str,
        image_pred: ModalityPrediction | None,
        audio_pred: ModalityPrediction | None,
        image_open_set: OpenSetDecision | None,
        audio_open_set: OpenSetDecision | None,
        ecology: EcologicalSummary | None,
    ) -> str:
        parts: list[str] = []

        if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
            parts.append(
                f"Assessment=POTENTIALLY_UNFAMILIAR (Priority={priority}). Closed-set classifiers flagged out-of-distribution "
                f"patterns (nearest known candidate: {fusion.common_name or fusion.candidate_species or 'none'}; "
                "this must NOT be interpreted as an automatic new-species discovery)."
            )
        elif fusion.assessment == "KNOWN":
            parts.append(
                f"Assessment=KNOWN (Priority={priority}). Observation aligns with {fusion.common_name} "
                f"({fusion.scientific_name}, {fusion.candidate_species}) at calibrated confidence {fusion.confidence:.3f}."
            )
        elif fusion.assessment == "NOISE":
            parts.append(
                f"Assessment=NOISE (Priority={priority}). Acoustic/signal evidence indicates environmental or "
                "non-biological background interference rather than a target avian call."
            )
        elif fusion.assessment == "INSUFFICIENT_EVIDENCE":
            parts.append(
                f"Assessment=INSUFFICIENT_EVIDENCE (Priority={priority}). Available inputs lack sufficient usable "
                "signal or quality for reliable species classification."
            )
        else:
            parts.append(
                f"Assessment=AMBIGUOUS (Priority={priority}, agreement={fusion.evidence_agreement}). "
                f"Leading candidate is {fusion.common_name or fusion.candidate_species or 'unresolved'} "
                f"(confidence={fusion.confidence:.3f}) with unresolved uncertainty requiring verification."
            )

        if image_pred is not None and image_pred.status == "OK" and image_open_set is not None:
            parts.append(
                f"Image evidence: top1={image_pred.predicted_species} ({image_pred.calibrated_confidence:.3f}, "
                f"margin={image_pred.margin_top1_vs_top2:.3f}, cos_dist={image_pred.prototype_cosine_distance:.4f}, "
                f"open_set={image_open_set.assessment}, quality={image_pred.quality.severity})."
            )
        elif "image" in fusion.modalities_missing:
            parts.append("Image evidence: not provided.")

        if audio_pred is not None and audio_pred.status == "OK" and audio_open_set is not None:
            seg = audio_pred.audio_segment_stats
            seg_txt = (
                f", usable_segments={seg.usable_non_silent_segments}, seg_disagree={seg.segment_disagreement_score:.2f}"
                if seg is not None
                else ""
            )
            parts.append(
                f"Audio evidence: top1={audio_pred.predicted_species} ({audio_pred.calibrated_confidence:.3f}, "
                f"margin={audio_pred.margin_top1_vs_top2:.3f}, cos_dist={audio_pred.prototype_cosine_distance:.4f}, "
                f"open_set={audio_open_set.assessment}, quality={audio_pred.quality.severity}{seg_txt})."
            )
        elif "audio" in fusion.modalities_missing:
            parts.append("Audio evidence: not provided.")

        if ecology is not None:
            parts.append(
                f"Ecological plausibility ({ecology.species_code}): {ecology.interpretation} "
                f"(geographic={ecology.geographic_support}, seasonal={ecology.seasonal_support}, "
                f"reference_n={ecology.reference_sample_size}); "
                "missing GBIF/habitat fields are preserved as insufficient evidence."
            )

        if fusion.fusion_notes:
            parts.append("Fusion notes: " + " ".join(fusion.fusion_notes))
        parts.append(f"Recommended next action: {recommended_action}.")
        return " ".join(parts)


def determine_priority_and_action(
    fusion: FusionDecision,
    image_pred: ModalityPrediction | None,
    audio_pred: ModalityPrediction | None,
    image_open_set: OpenSetDecision | None,
    audio_open_set: OpenSetDecision | None,
    ecology: EcologicalSummary | None,
) -> tuple[PriorityLevel, str]:
    """Apply transparent conservative prioritization across LOW, MEDIUM, HIGH, CRITICAL."""
    if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
        both_unfam = fusion.evidence_agreement == "AGREE_POTENTIALLY_UNFAMILIAR"
        max_nov = max(
            [d.novelty_score for d in (image_open_set, audio_open_set) if d is not None],
            default=0.0,
        )
        clean_signal = any(
            p is not None and p.status == "OK" and p.quality.severity == "OK"
            for p in (image_pred, audio_pred)
        )
        if both_unfam or (max_nov >= 0.72 and clean_signal):
            return (
                "CRITICAL",
                "CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION",
            )
        return (
            "HIGH",
            "ROUTE_TO_UNFAMILIAR_CLUSTER_AND_EXPERT_REVIEW",
        )

    if fusion.assessment == "AMBIGUOUS":
        if fusion.evidence_agreement in {
            "DISAGREE_MULTIMODAL",
            "CONFLICT_KNOWN_VS_UNFAMILIAR",
            "AGREE_SPECIES_ECOLOGY_CONFLICT",
            "SINGLE_MODALITY_IMAGE_ONLY_ECOLOGY_CONFLICT",
            "SINGLE_MODALITY_AUDIO_ONLY_ECOLOGY_CONFLICT",
        } or (ecology is not None and ecology.interpretation == "UNUSUAL"):
            return (
                "HIGH",
                "EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT",
            )
        return (
            "MEDIUM",
            "REQUEST_COMPLEMENTARY_MODALITY_OR_SEGMENT_REVIEW",
        )

    if fusion.assessment == "INSUFFICIENT_EVIDENCE":
        return (
            "MEDIUM",
            "INSPECT_SENSOR_HEALTH_AND_REACQUIRE_MEDIA",
        )

    if fusion.assessment == "NOISE":
        return (
            "LOW",
            "ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS",
        )

    # KNOWN
    if ecology is not None and ecology.interpretation == "INSUFFICIENT_EVIDENCE":
        return (
            "LOW",
            "LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT",
        )
    return (
        "LOW",
        "LOG_KNOWN_SPECIES_OBSERVATION",
    )


def build_investigation_result(
    observation_id: str,
    fusion: FusionDecision,
    image_pred: ModalityPrediction | None,
    audio_pred: ModalityPrediction | None,
    image_open_set: OpenSetDecision | None,
    audio_open_set: OpenSetDecision | None,
    ecology: EcologicalSummary | None,
    provenance: dict[str, object],
    explainer: ExplanationProvider | None = None,
) -> InvestigationResult:
    """Assemble final backend-ready InvestigationResult payload."""
    explainer = explainer or DeterministicEvidenceExplainer()
    priority, action = determine_priority_and_action(
        fusion, image_pred, audio_pred, image_open_set, audio_open_set, ecology
    )
    explanation = explainer.explain(
        fusion, priority, action, image_pred, audio_pred, image_open_set, audio_open_set, ecology
    )

    top3_map = {}
    if image_pred is not None and image_pred.top3_predictions:
        top3_map["image"] = image_pred.top3_predictions
    if audio_pred is not None and audio_pred.top3_predictions:
        top3_map["audio"] = audio_pred.top3_predictions

    warnings: list[str] = []
    if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
        warnings.append("Never claim discovery of a new species solely from unfamiliar detection.")
    if len(fusion.modalities_present) == 1:
        warnings.append(f"Single-modality inference ({fusion.modalities_present[0]} only).")
    if ecology is not None and ecology.interpretation == "INSUFFICIENT_EVIDENCE":
        warnings.append("Ecological reference coverage insufficient or outside regional scope.")

    return InvestigationResult(
        observation_id=observation_id,
        assessment=fusion.assessment,
        candidate_species=fusion.candidate_species,
        common_name=fusion.common_name,
        scientific_name=fusion.scientific_name,
        top3_per_modality=top3_map,
        confidence=fusion.confidence,
        uncertainty_entropy=fusion.uncertainty_entropy,
        uncertainty_margin=fusion.uncertainty_margin,
        image_evidence=image_pred,
        audio_evidence=audio_pred,
        image_open_set=image_open_set,
        audio_open_set=audio_open_set,
        ecological_plausibility=ecology,
        evidence_agreement=fusion.evidence_agreement,
        investigation_priority=priority,
        explanation=explanation,
        explanation_source=explainer.provider_name,
        recommended_next_action=action,
        model_and_threshold_provenance=dict(provenance),
        warnings=warnings,
    )
