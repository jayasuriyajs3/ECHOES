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


_ACTION_PROSE = {
    "CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION": (
        "Group with similar unfamiliar observations and escalate to an ornithologist for taxonomic review"
    ),
    "ROUTE_TO_UNFAMILIAR_CLUSTER_AND_EXPERT_REVIEW": (
        "Add to the unfamiliar-observation review queue and verify in the field or lab"
    ),
    "EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT": (
        "Hold for expert verification because visual, acoustic, or regional ecological evidence disagrees"
    ),
    "REQUEST_COMPLEMENTARY_MODALITY_OR_SEGMENT_REVIEW": (
        "Request a clearer recording or matching photograph/audio clip and review the strongest call segments"
    ),
    "INSPECT_SENSOR_HEALTH_AND_REACQUIRE_MEDIA": (
        "Inspect camera/microphone quality and reacquire clearer field media"
    ),
    "ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS": (
        "Archive as background environmental noise and exclude from biodiversity species counts"
    ),
    "LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT": (
        "Log as a confirmed species sighting while noting limited local GBIF reference coverage"
    ),
    "LOG_KNOWN_SPECIES_OBSERVATION": (
        "Log as a confirmed known-species observation"
    ),
}

_MODALITY_ASSESSMENT_PROSE = {
    "KNOWN": "matched a known species",
    "AMBIGUOUS": "was inconclusive and flagged for review",
    "POTENTIALLY_UNFAMILIAR": "showed unfamiliar characteristics outside known species profiles",
    "NOISE": "was rejected as background/environmental noise",
    "INSUFFICIENT_EVIDENCE": "lacked usable signal quality",
}

_AGREEMENT_PROSE = {
    "AGREE_KNOWN": "both photograph and recording agreed",
    "AGREE_SPECIES_MIXED_CERTAINTY": "both modalities pointed to the same species with uneven certainty",
    "AGREE_SPECIES_BOTH_UNCERTAIN": "both modalities leaned toward the same candidate but with low confidence",
    "AGREE_SPECIES_ECOLOGY_CONFLICT": "both sensors agreed, but local ecology records flagged an anomaly",
    "AGREE_NOISE": "both sensors recorded background interference",
    "AGREE_POTENTIALLY_UNFAMILIAR": "both sensors detected unfamiliar biological traits",
    "DISAGREE_MULTIMODAL": "visual and acoustic models identified different species",
    "DISAGREE_QUALITY_WEIGHTED": "modalities disagreed and the clearer signal was prioritized for review",
    "CONFLICT_KNOWN_VS_UNFAMILIAR": "one modality flagged an unfamiliar pattern while the other favored a known bird",
    "CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE": "the audio clip showed uncertain noise cues alongside a coherent bird call that disagreed with the image",
    "UNFAMILIAR_FLAGGED_IN_ONE_MODALITY": "one modality detected an unfamiliar pattern",
    "SINGLE_MODALITY_IMAGE_ONLY": "only a photograph was supplied",
    "SINGLE_MODALITY_AUDIO_ONLY": "only an audio recording was supplied",
    "SINGLE_MODALITY_IMAGE_ONLY_ECOLOGY_CONFLICT": "only a photograph was supplied and regional ecology raised a caveat",
    "SINGLE_MODALITY_AUDIO_ONLY_ECOLOGY_CONFLICT": "only an audio recording was supplied and regional ecology raised a caveat",
    "IMAGE_VALID_AUDIO_NON_BIOLOGICAL": "the photograph was accepted while the audio clip was excluded as non-biological noise or low energy",
    "AUDIO_VALID_IMAGE_NON_BIOLOGICAL": "the recording was accepted while the image was excluded as unusable or non-biological",
    "BOTH_INSUFFICIENT": "neither file met minimum signal quality",
    "NO_VALID_MEDIA": "no readable image or audio file was available",
}


class DeterministicEvidenceExplainer:
    """Conservative, reproducible officer-facing explanation generator backed by observed metrics."""

    provider_name: str = "deterministic_evidence_engine_v2"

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
        species_label = fusion.common_name or fusion.candidate_species or "an unresolved species"
        sci_txt = f" ({fusion.scientific_name})" if fusion.scientific_name else ""
        agreement_txt = _AGREEMENT_PROSE.get(fusion.evidence_agreement, "evidence sources were combined")

        if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
            parts.append(
                f"Potentially unfamiliar observation ({priority.lower()} priority): {agreement_txt}. "
                f"The closest known reference was {species_label}{sci_txt}, so this requires specialist review "
                "and must not be treated automatically as a new species discovery."
            )
        elif fusion.assessment == "KNOWN":
            parts.append(
                f"Confirmed known species ({priority.lower()} priority): {species_label}{sci_txt} "
                f"at {fusion.confidence * 100:.1f}% calibrated confidence ({agreement_txt})."
            )
        elif fusion.assessment == "NOISE":
            parts.append(
                f"Non-biological / background noise ({priority.lower()} priority): acoustic and visual checks "
                "indicate environmental interference rather than a target bird call."
            )
        elif fusion.assessment == "INSUFFICIENT_EVIDENCE":
            parts.append(
                f"Insufficient usable evidence ({priority.lower()} priority): the submitted file(s) did not "
                "contain enough clear visual or acoustic signal for species identification."
            )
        else:
            parts.append(
                f"Ambiguous finding ({priority.lower()} priority): {agreement_txt}. "
                f"Leading candidate is {species_label}{sci_txt} at {fusion.confidence * 100:.1f}% confidence, "
                "with unresolved uncertainty requiring verification."
            )

        if image_pred is not None and image_pred.status == "OK" and image_open_set is not None:
            img_name = image_pred.common_name or image_pred.predicted_species or "unknown"
            img_status = "accepted" if image_open_set.assessment == "KNOWN" else (
                "rejected" if image_open_set.assessment in {"NOISE", "INSUFFICIENT_EVIDENCE"} else "held cautiously"
            )
            img_outcome = _MODALITY_ASSESSMENT_PROSE.get(image_open_set.assessment, "was evaluated")
            parts.append(
                f"Photo evidence was {img_status} ({img_outcome}): top match {img_name} "
                f"at {image_pred.calibrated_confidence * 100:.1f}% confidence "
                f"(margin {image_pred.margin_top1_vs_top2:.2f}, image quality {image_pred.quality.severity.lower()})."
            )
        elif "image" in fusion.modalities_missing:
            parts.append("Photo evidence: no photograph was provided.")

        if audio_pred is not None and audio_pred.status == "OK" and audio_open_set is not None:
            aud_name = audio_pred.common_name or audio_pred.predicted_species or "unknown"
            aud_status = "accepted" if audio_open_set.assessment == "KNOWN" else (
                "rejected" if audio_open_set.assessment in {"NOISE", "INSUFFICIENT_EVIDENCE"} else "held cautiously"
            )
            aud_outcome = _MODALITY_ASSESSMENT_PROSE.get(audio_open_set.assessment, "was evaluated")
            seg = audio_pred.audio_segment_stats
            seg_txt = (
                f", {seg.usable_non_silent_segments} usable call segment(s) with "
                f"{seg.segment_agreement_ratio * 100:.0f}% consistency"
                if seg is not None
                else ""
            )
            reason_txt = f" Reason: {audio_open_set.reasons[0]}" if audio_open_set.assessment == "NOISE" and audio_open_set.reasons else ""
            parts.append(
                f"Audio evidence was {aud_status} ({aud_outcome}): top match {aud_name} "
                f"at {audio_pred.calibrated_confidence * 100:.1f}% confidence "
                f"(signal quality {audio_pred.quality.severity.lower()}{seg_txt}).{reason_txt}"
            )
        elif "audio" in fusion.modalities_missing:
            parts.append("Audio evidence: no audio recording was provided.")

        if ecology is not None:
            if ecology.interpretation == "SUPPORTED":
                parts.append(
                    f"Regional ecology supports {ecology.species_code} here based on {ecology.reference_sample_size} "
                    "historical GBIF records (used as supporting context only, never as sole confirmation)."
                )
            elif ecology.interpretation == "UNUSUAL":
                parts.append(
                    f"Regional ecology flagged an unusual occurrence for {ecology.species_code} compared to "
                    f"{ecology.reference_sample_size} GBIF reference records in this zone."
                )
            else:
                parts.append(
                    f"Regional ecology reference coverage was insufficient ({ecology.reference_sample_size} records), "
                    "so no location penalty was applied."
                )

        if fusion.fusion_notes:
            parts.append("Decision summary: " + " ".join(fusion.fusion_notes))
        action_prose = _ACTION_PROSE.get(recommended_action, recommended_action.replace("_", " ").lower())
        parts.append(f"Recommended next step: {action_prose}.")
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
            "DISAGREE_QUALITY_WEIGHTED",
            "CONFLICT_KNOWN_VS_UNFAMILIAR",
            "CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE",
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
