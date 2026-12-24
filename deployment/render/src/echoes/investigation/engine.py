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
        "Compare this observation with similar unfamiliar detections and request specialist verification."
    ),
    "ROUTE_TO_UNFAMILIAR_CLUSTER_AND_EXPERT_REVIEW": (
        "Group this observation with similar unfamiliar detections and schedule specialist review."
    ),
    "EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT": (
        "Request expert review to resolve conflicting evidence."
    ),
    "REQUEST_COMPLEMENTARY_MODALITY_OR_SEGMENT_REVIEW": (
        "Collect a complementary photo or recording and review the strongest acoustic segments."
    ),
    "INSPECT_SENSOR_HEALTH_AND_REACQUIRE_MEDIA": (
        "Inspect camera or microphone quality and acquire clearer field media."
    ),
    "ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS": (
        "Archive as environmental noise and exclude from species counts."
    ),
    "LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT": (
        "Record this observation in the wildlife monitoring registry and note limited regional reference coverage."
    ),
    "LOG_KNOWN_SPECIES_OBSERVATION": (
        "Record this observation in the wildlife monitoring registry."
    ),
}

_MODALITY_ASSESSMENT_PROSE = {
    "KNOWN": "matched a known baseline species",
    "AMBIGUOUS": "remained inconclusive and requires verification",
    "POTENTIALLY_UNFAMILIAR": "exhibited traits outside the known baseline reference distribution",
    "NOISE": "was classified as background environmental noise",
    "INSUFFICIENT_EVIDENCE": "did not meet minimum usable signal quality",
}


def _species_phrase(common: str | None, scientific: str | None, code: str | None) -> str:
    label = common or code or "an unresolved candidate"
    if scientific:
        return f"{label} ({scientific})"
    return label


class DeterministicEvidenceExplainer:
    """Conservative, structured officer-facing explanation generator backed by observed metrics."""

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
        sections: list[str] = []
        species_label = _species_phrase(fusion.common_name, fusion.scientific_name, fusion.candidate_species)
        has_img = image_pred is not None and image_pred.status == "OK" and image_open_set is not None
        has_aud = audio_pred is not None and audio_pred.status == "OK" and audio_open_set is not None

        # 1. Investigation Summary
        if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
            ref_txt = (
                f" The closest known reference species was {species_label}, which must not be treated as a confirmed species identification."
                if fusion.candidate_species
                else ""
            )
            summary_txt = (
                f"Potentially unfamiliar biological signal flagged at {priority.lower()} priority."
                f"{ref_txt} Specialist verification is required before any taxonomic conclusion."
            )
        elif fusion.assessment == "KNOWN":
            summary_txt = (
                f"Known species match: {species_label} at {fusion.confidence * 100:.1f}% calibrated confidence "
                f"({priority.lower()} priority)."
            )
        elif fusion.assessment == "NOISE":
            if has_aud and not has_img:
                summary_txt = (
                    f"Environmental noise detected ({priority.lower()} priority): acoustic checks indicate "
                    "non-biological or background interference with no reliable target bird call."
                )
            elif has_img and not has_aud:
                summary_txt = (
                    f"Environmental noise detected ({priority.lower()} priority): visual checks indicate "
                    "no reliable target bird subject."
                )
            else:
                summary_txt = (
                    f"Environmental noise detected ({priority.lower()} priority): submitted media indicates "
                    "background interference rather than a target wildlife observation."
                )
        elif fusion.assessment == "INSUFFICIENT_EVIDENCE":
            summary_txt = (
                f"Insufficient evidence ({priority.lower()} priority): the supplied media lacked enough "
                "usable signal quality for reliable classification."
            )
        else:
            if has_img and has_aud and image_pred.predicted_species != audio_pred.predicted_species:
                img_sp = _species_phrase(image_pred.common_name, image_pred.scientific_name, image_pred.predicted_species)
                aud_sp = _species_phrase(audio_pred.common_name, audio_pred.scientific_name, audio_pred.predicted_species)
                summary_txt = (
                    f"Conflicting wildlife evidence requiring review ({priority.lower()} priority): "
                    f"the photograph favored {img_sp} while the recording favored {aud_sp}. "
                    f"Current leading candidate is {species_label}."
                )
            else:
                summary_txt = (
                    f"Identification requires review ({priority.lower()} priority): leading candidate is "
                    f"{species_label} at {fusion.confidence * 100:.1f}% calibrated confidence, "
                    "with unresolved uncertainty."
                )
        sections.append(f"Investigation Summary: {summary_txt}")

        # 2. Visual Findings (only if an image was supplied)
        if image_pred is not None:
            if image_pred.status == "OK" and image_open_set is not None:
                img_sp = _species_phrase(image_pred.common_name, image_pred.scientific_name, image_pred.predicted_species)
                img_outcome = _MODALITY_ASSESSMENT_PROSE.get(image_open_set.assessment, "was evaluated")
                if image_open_set.assessment == "NOISE":
                    vis_txt = (
                        f"Photograph {img_outcome} (image quality: {image_pred.quality.severity.lower()})."
                    )
                else:
                    vis_txt = (
                        f"Photograph {img_outcome}; top candidate {img_sp} at "
                        f"{(image_pred.calibrated_confidence or 0.0) * 100:.1f}% calibrated confidence "
                        f"(margin {(image_pred.margin_top1_vs_top2 or 0.0):.2f}, image quality {image_pred.quality.severity.lower()})."
                    )
                sections.append(f"Visual Findings: {vis_txt}")
            else:
                sections.append(
                    f"Visual Findings: Photograph could not be decoded reliably ({image_pred.error_message or image_pred.quality.decoding_status})."
                )

        # 3. Acoustic Findings (only if audio was supplied)
        if audio_pred is not None:
            if audio_pred.status == "OK" and audio_open_set is not None:
                aud_sp = _species_phrase(audio_pred.common_name, audio_pred.scientific_name, audio_pred.predicted_species)
                aud_outcome = _MODALITY_ASSESSMENT_PROSE.get(audio_open_set.assessment, "was evaluated")
                seg = audio_pred.audio_segment_stats
                if seg is None:
                    seg_txt = ""
                elif seg.usable_non_silent_segments <= 1:
                    seg_txt = " One usable segment. Cross-segment consistency cannot be established."
                else:
                    seg_txt = (
                        f" {seg.usable_non_silent_segments} usable segments with "
                        f"{seg.segment_agreement_ratio * 100:.0f}% cross-segment consistency."
                    )
                if audio_open_set.assessment == "NOISE":
                    reason_txt = f" ({audio_open_set.reasons[0]})" if audio_open_set.reasons else ""
                    aud_txt = (
                        f"Audio recording {aud_outcome} (signal quality: {audio_pred.quality.severity.lower()})."
                        f"{seg_txt}{reason_txt}"
                    )
                else:
                    aud_txt = (
                        f"Audio recording {aud_outcome}; top candidate {aud_sp} at "
                        f"{(audio_pred.calibrated_confidence or 0.0) * 100:.1f}% calibrated confidence "
                        f"(signal quality: {audio_pred.quality.severity.lower()}).{seg_txt}"
                    )
                sections.append(f"Acoustic Findings: {aud_txt}")
            else:
                sections.append(
                    f"Acoustic Findings: Audio recording could not be decoded reliably ({audio_pred.error_message or audio_pred.quality.decoding_status})."
                )

        # 4. Ecological Context (only if ecological lookup ran and assessment is not NOISE)
        if ecology is not None and fusion.assessment != "NOISE":
            eco_sp = _species_phrase(fusion.common_name, None, ecology.species_code)
            if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
                eco_txt = (
                    f"Ecological information applies to the closest known reference species ({eco_sp}, "
                    f"{ecology.reference_sample_size} cleaned GBIF records). It does not establish the identity of this unfamiliar observation."
                )
            elif ecology.interpretation == "SUPPORTED":
                if fusion.assessment == "KNOWN":
                    eco_txt = (
                        f"Regional reference records support {eco_sp} within the selected area "
                        f"({ecology.reference_sample_size} cleaned GBIF records; supporting context only)."
                    )
                else:
                    eco_txt = (
                        f"Regional reference records support the candidate ({eco_sp}, {ecology.reference_sample_size} "
                        "cleaned GBIF records), but additional evidence is required."
                    )
            elif ecology.interpretation == "UNUSUAL":
                eco_txt = (
                    f"Regional GBIF records flagged an unusual location or season for {eco_sp} "
                    f"({ecology.reference_sample_size} reference records)."
                )
            else:
                eco_txt = (
                    f"Regional ecological reference coverage was insufficient ({ecology.reference_sample_size} records); "
                    "missing records never imply biological absence."
                )
            if ecology.seasonal_support in {"INSUFFICIENT_EVIDENCE", "INSUFFICIENT_REFERENCE_DATA"}:
                eco_txt += " Seasonal evidence unavailable."
            sections.append(f"Ecological Context: {eco_txt}")

        # 5. Sources of Uncertainty (only relevant items)
        uncertainties: list[str] = []
        if len(fusion.modalities_present) == 1:
            present_mod = fusion.modalities_present[0]
            missing_mod = "acoustic" if present_mod == "image" else "visual"
            uncertainties.append(f"Single-modality submission (no {missing_mod} evidence supplied).")
        if has_img and has_aud and image_pred.predicted_species != audio_pred.predicted_species:
            uncertainties.append("Visual and acoustic models identified different candidate species.")
        if audio_pred is not None and audio_pred.audio_segment_stats is not None:
            if audio_pred.audio_segment_stats.usable_non_silent_segments == 1:
                uncertainties.append("Only one usable audio segment was available, so cross-segment consistency is unknown.")
            elif audio_pred.audio_segment_stats.has_segment_disagreement:
                uncertainties.append("Acoustic segments varied across the recording, suggesting overlapping or shifting calls.")
        for p in (image_pred, audio_pred):
            if p is not None and p.quality.severity in {"CAUTION", "POOR", "CORRUPTED"}:
                uncertainties.append(f"{p.modality.title()} signal quality rated {p.quality.severity.lower()}.")
        if fusion.assessment == "POTENTIALLY_UNFAMILIAR":
            uncertainties.append("Predictions cover only the 10 known baseline species; unfamiliarity is not a confirmed new-species discovery.")
        if uncertainties:
            sections.append("Sources of Uncertainty: " + " ".join(uncertainties))

        # 6. Recommended Next Action
        action_prose = _ACTION_PROSE.get(recommended_action)
        if not action_prose:
            action_prose = recommended_action.replace("_", " ").capitalize() + "."
        sections.append(f"Recommended Next Action: {action_prose}")
        return "\n".join(sections)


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
    if hasattr(explainer, "explain_with_provenance"):
        explanation, expl_source = explainer.explain_with_provenance(
            fusion, priority, action, image_pred, audio_pred, image_open_set, audio_open_set, ecology
        )
    else:
        explanation = explainer.explain(
            fusion, priority, action, image_pred, audio_pred, image_open_set, audio_open_set, ecology
        )
        expl_source = explainer.provider_name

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
        explanation_source=expl_source,
        recommended_next_action=action,
        model_and_threshold_provenance=dict(provenance),
        warnings=warnings,
    )
