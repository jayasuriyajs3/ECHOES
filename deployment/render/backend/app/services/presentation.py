"""Centralized assessment-aware scientific presentation and human-readable recommendations."""

from __future__ import annotations

from typing import Any

RECOMMENDATION_LABELS: dict[str, str] = {
    "LOG_KNOWN_SPECIES_OBSERVATION": "Record this observation in the wildlife monitoring registry.",
    "LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT": (
        "Record this observation in the wildlife monitoring registry and note limited regional reference coverage."
    ),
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
}

DISAGREEMENT_AGREEMENTS = frozenset(
    {
        "DISAGREE_MULTIMODAL",
        "DISAGREE_QUALITY_WEIGHTED",
        "CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE",
        "CONFLICT_KNOWN_VS_UNFAMILIAR",
    }
)


def format_explanation_source(source: str | None) -> str:
    """Return accurate scientific attribution for the generated explanation."""
    s = str(source or "").strip().lower()
    if s in {"adaption_ai_gemma_lora", "adaption_ai_inference"}:
        return "Adaption AI Fine-Tuned Gemma"
    if "fallback" in s:
        return "Deterministic Fallback"
    return "ECHOES Scientific Evidence Engine"


def format_recommendation(action_enum: str | None) -> str:
    """Translate internal action enum into clear field-officer prose with graceful fallback."""
    if not action_enum:
        return "Review this observation with a regional wildlife specialist."
    raw = str(action_enum).strip()
    key = raw.upper()
    if key in RECOMMENDATION_LABELS:
        return RECOMMENDATION_LABELS[key]
    if "_" not in raw and " " in raw:
        return raw if raw.endswith(".") else f"{raw}."
    words = [w.lower() for w in key.split("_") if w]
    if not words:
        return "Review this observation with a regional wildlife specialist."
    sentence = " ".join(words).capitalize()
    return sentence if sentence.endswith(".") else f"{sentence}."


def has_cross_modal_disagreement(payload: dict[str, Any]) -> bool:
    """Determine whether visual and acoustic modalities produced conflicting species evidence."""
    agreement = str(payload.get("evidence_agreement") or "")
    if agreement in DISAGREEMENT_AGREEMENTS:
        return True
    img = payload.get("image_evidence")
    aud = payload.get("audio_evidence")
    if (
        isinstance(img, dict)
        and isinstance(aud, dict)
        and img.get("status") == "OK"
        and aud.get("status") == "OK"
        and img.get("predicted_species")
        and aud.get("predicted_species")
        and img.get("predicted_species") != aud.get("predicted_species")
    ):
        return True
    return False


def is_margin_applicable(payload: dict[str, Any]) -> bool:
    """Return False when Top-1 vs Top-2 margin is a cross-modal placeholder or inapplicable."""
    assessment = str(payload.get("assessment") or "")
    if assessment in {"NOISE", "INSUFFICIENT_EVIDENCE"}:
        return False
    if has_cross_modal_disagreement(payload):
        return False
    return True


def _format_candidate_pair(ev: dict[str, Any] | None) -> str | None:
    if not isinstance(ev, dict) or ev.get("status") != "OK":
        return None
    name = ev.get("common_name") or ev.get("predicted_species")
    if not name:
        return None
    conf = ev.get("calibrated_confidence")
    if isinstance(conf, (int, float)):
        return f"{name} — {float(conf) * 100:.1f}%"
    return str(name)


def present_investigation_outcome(payload: dict[str, Any]) -> dict[str, Any]:
    """Build scientifically accurate, assessment-aware headings, labels, and cautions."""
    assessment = str(payload.get("assessment") or "AMBIGUOUS")
    common_name = payload.get("common_name") or payload.get("candidate_species")
    scientific_name = payload.get("scientific_name") or ""
    cand_code = payload.get("candidate_species")
    conf = payload.get("confidence")
    img_ev = payload.get("image_evidence")
    aud_ev = payload.get("audio_evidence")
    has_img = isinstance(img_ev, dict) and img_ev.get("status") == "OK"
    has_aud = isinstance(aud_ev, dict) and aud_ev.get("status") == "OK"
    disagree = has_cross_modal_disagreement(payload)

    if assessment == "KNOWN":
        return {
            "assessment": assessment,
            "status_label": "Known Species",
            "primary_heading": common_name or "Known Species",
            "secondary_heading": scientific_name or "Verified closed-set baseline species",
            "confidence_label": "Calibrated Identification Confidence",
            "confidence_pct_text": f"{float(conf) * 100:.1f}%" if isinstance(conf, (int, float)) else "Not applicable",
            "margin_applicable": True,
            "caution_banner": None,
            "closest_reference_text": None,
            "visual_candidate_text": _format_candidate_pair(img_ev),
            "acoustic_candidate_text": _format_candidate_pair(aud_ev),
            "recommended_action_text": format_recommendation(payload.get("recommended_next_action")),
        }

    if assessment == "POTENTIALLY_UNFAMILIAR":
        ref_name = (
            f"{common_name} ({scientific_name})"
            if common_name and scientific_name
            else (common_name or cand_code or "Unavailable")
        )
        return {
            "assessment": assessment,
            "status_label": "Potentially Unfamiliar",
            "primary_heading": "Potentially Unfamiliar Species",
            "secondary_heading": "Outside the known species reference distribution",
            "confidence_label": "Closest Reference Confidence",
            "confidence_pct_text": f"{float(conf) * 100:.1f}%" if isinstance(conf, (int, float)) else "Not applicable",
            "margin_applicable": is_margin_applicable(payload),
            "caution_banner": (
                "This observation differs from the known reference species. "
                "Specialist verification is required before any taxonomic conclusion."
            ),
            "closest_reference_text": ref_name if cand_code else None,
            "visual_candidate_text": _format_candidate_pair(img_ev),
            "acoustic_candidate_text": _format_candidate_pair(aud_ev),
            "recommended_action_text": format_recommendation(payload.get("recommended_next_action")),
        }

    if assessment == "NOISE":
        if has_aud and not has_img:
            secondary = "No reliable target bird call identified"
        elif has_img and not has_aud:
            secondary = "No reliable target wildlife subject identified in photograph"
        else:
            secondary = "No reliable wildlife vocalization or visual target identified"
        return {
            "assessment": assessment,
            "status_label": "Environmental Noise",
            "primary_heading": "Environmental Noise Detected",
            "secondary_heading": secondary,
            "confidence_label": "Signal Rejection Context",
            "confidence_pct_text": "Not applicable (rejected as noise)",
            "margin_applicable": False,
            "caution_banner": None,
            "closest_reference_text": None,
            "visual_candidate_text": None,
            "acoustic_candidate_text": None,
            "recommended_action_text": format_recommendation(payload.get("recommended_next_action")),
        }

    if assessment == "INSUFFICIENT_EVIDENCE":
        return {
            "assessment": assessment,
            "status_label": "Insufficient Evidence",
            "primary_heading": "Insufficient Evidence",
            "secondary_heading": "Additional or higher-quality evidence required",
            "confidence_label": "Identification Confidence",
            "confidence_pct_text": "Not applicable",
            "margin_applicable": False,
            "caution_banner": None,
            "closest_reference_text": None,
            "visual_candidate_text": None,
            "acoustic_candidate_text": None,
            "recommended_action_text": format_recommendation(payload.get("recommended_next_action")),
        }

    # AMBIGUOUS
    leading_ref = (
        f"{common_name} ({scientific_name})"
        if common_name and scientific_name
        else (common_name or cand_code)
    )
    return {
        "assessment": assessment,
        "status_label": "Requires Review",
        "primary_heading": "Conflicting Wildlife Evidence" if disagree else "Identification Requires Review",
        "secondary_heading": (
            "Visual and acoustic models proposed different species candidates"
            if disagree
            else "Evidence is inconclusive and requires human verification"
        ),
        "confidence_label": "Leading Candidate Confidence" if leading_ref else "Identification Confidence",
        "confidence_pct_text": f"{float(conf) * 100:.1f}%" if isinstance(conf, (int, float)) else "Not applicable",
        "margin_applicable": not disagree,
        "caution_banner": None,
        "closest_reference_text": leading_ref,
        "visual_candidate_text": _format_candidate_pair(img_ev),
        "acoustic_candidate_text": _format_candidate_pair(aud_ev),
        "recommended_action_text": format_recommendation(payload.get("recommended_next_action")),
    }


def format_ecological_summary_prose(
    ecology: dict[str, Any] | None,
    assessment: str,
    common_name: str | None = None,
) -> dict[str, Any]:
    """Generate scientifically accurate ecological interpretation text without misleading claims."""
    if not ecology:
        return {
            "headline": "Ecological reference lookup was not performed.",
            "detail": "No known candidate species or geographic context was available. Missing coverage never implies species absence.",
            "show_prominently": assessment != "NOISE",
        }

    interp = str(ecology.get("interpretation") or "INSUFFICIENT_EVIDENCE")
    geo = str(ecology.get("geographic_support") or "INSUFFICIENT_EVIDENCE")
    seasonal = str(ecology.get("seasonal_support") or "INSUFFICIENT_EVIDENCE")
    elev = str(ecology.get("elevation_compatibility") or "NOT_PROVIDED")
    hab = str(ecology.get("habitat_support") or "NOT_PROVIDED")
    n_rec = int(ecology.get("reference_sample_size") or 0)
    sp_label = common_name or ecology.get("species_code") or "the candidate species"

    if assessment == "NOISE":
        return {
            "headline": "Candidate ecological context withheld from primary summary (signal classified as environmental noise).",
            "detail": f"Optional reference diagnostics recorded {n_rec} cleaned GBIF records for {sp_label}.",
            "show_prominently": False,
        }

    if assessment == "POTENTIALLY_UNFAMILIAR":
        headline = (
            "Ecological information applies to the closest known reference species. "
            "It does not establish the identity of this unfamiliar observation."
        )
    elif assessment == "KNOWN" and geo == "SUPPORTED":
        headline = "Regional reference records support this species within the selected area."
    elif assessment == "AMBIGUOUS" and geo == "SUPPORTED":
        headline = "Regional reference records support the candidate, but additional evidence is required."
    elif interp == "UNUSUAL":
        headline = (
            f"Regional reference records indicate an unusual geographic or seasonal pattern for {sp_label} "
            f"({n_rec} cleaned GBIF records)."
        )
    else:
        headline = (
            f"Regional ecological reference coverage is insufficient ({n_rec} cleaned GBIF records); "
            "absence of nearby records never proves biological absence."
        )

    seasonal_text = "Seasonal evidence unavailable." if seasonal in {"INSUFFICIENT_EVIDENCE", "INSUFFICIENT_REFERENCE_DATA"} else f"Seasonal support: {seasonal}."
    elev_text = "Elevation information not provided." if elev in {"NOT_PROVIDED", "UNAVAILABLE"} else f"Elevation compatibility: {elev}."
    hab_text = "Habitat information not provided." if hab in {"NOT_PROVIDED", "UNAVAILABLE"} else f"Habitat support: {hab}."

    return {
        "headline": headline,
        "detail": f"{seasonal_text} {elev_text} {hab_text} Local occurrence counts reflect GBIF observation density rather than true population abundance.",
        "show_prominently": True,
    }


def build_alert_title(
    priority: str,
    assessment: str,
    common_name: str | None,
    candidate_species: str | None,
) -> str:
    """Create scientifically accurate alert titles without presenting unfamiliar references as confirmed IDs."""
    ref = common_name or candidate_species
    if assessment == "POTENTIALLY_UNFAMILIAR":
        suffix = f" (closest known reference: {ref})" if ref else ""
        return f"{priority}: Potentially Unfamiliar Species{suffix}"
    if assessment == "AMBIGUOUS":
        suffix = f" (leading candidate: {ref})" if ref else ""
        return f"{priority}: Identification Requires Review{suffix}"
    if assessment == "NOISE":
        return f"{priority}: Environmental Noise Detected"
    if assessment == "INSUFFICIENT_EVIDENCE":
        return f"{priority}: Insufficient Evidence"
    return f"{priority}: {ref or 'Known Species'}"
