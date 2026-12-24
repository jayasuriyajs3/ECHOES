"""Phase 6 quality-aware multimodal decision fusion (Image + Audio + Ecology)."""

from __future__ import annotations

import math

from echoes.investigation.schemas import (
    EcologicalSummary,
    FusionDecision,
    ModalityPrediction,
    OpenSetDecision,
)


def _quality_weight(pred: ModalityPrediction, os_dec: OpenSetDecision) -> float:
    """Compute conservative reliability weight for a single modality."""
    if pred.status != "OK" or os_dec.assessment in {"INSUFFICIENT_EVIDENCE"}:
        return 0.0
    w = 1.0
    if pred.quality.severity == "CAUTION":
        w *= 0.80
    elif pred.quality.severity == "POOR":
        w *= 0.45
    if pred.modality == "audio" and pred.audio_segment_stats is not None:
        disagree = pred.audio_segment_stats.segment_disagreement_score
        if disagree >= 0.50:
            w *= 0.70
        elif disagree == 0.0 and pred.audio_segment_stats.usable_non_silent_segments >= 2:
            w *= 1.05
    if os_dec.assessment == "AMBIGUOUS":
        w *= 0.85
    elif os_dec.assessment == "NOISE":
        w *= 0.25
    return w


def _modality_strength(pred: ModalityPrediction, os_dec: OpenSetDecision) -> float:
    """Uncertainty- and margin-aware modality reliability score across differently calibrated CNNs."""
    w = _quality_weight(pred, os_dec)
    conf = float(pred.calibrated_confidence or 0.0)
    margin = float(pred.margin_top1_vs_top2 or 0.0)
    ent_norm = min(1.0, max(0.0, float(pred.normalized_entropy or 0.0)))
    # Combine calibrated probability, top1-top2 separation, and entropy certainty so
    # calibration temperature differences alone cannot dominate cross-modal ranking.
    certainty_term = 0.45 * conf + 0.35 * margin + 0.20 * (1.0 - ent_norm)
    return w * certainty_term


def _is_borderline_noise_biological_conflict(
    noisy_pred: ModalityPrediction,
    noisy_os: OpenSetDecision,
    valid_pred: ModalityPrediction,
    valid_os: OpenSetDecision,
) -> bool:
    """Detect when a NOISE-flagged modality still shows coherent biological evidence conflicting with the other."""
    if noisy_os.assessment != "NOISE" or noisy_pred.status != "OK":
        return False
    conf = float(noisy_pred.calibrated_confidence or 0.0)
    margin = float(noisy_pred.margin_top1_vs_top2 or 0.0)
    cos_dist = float(noisy_pred.prototype_cosine_distance or 1.0)
    sp_noisy = noisy_pred.predicted_species
    sp_valid = valid_pred.predicted_species
    if not sp_noisy or not sp_valid or sp_noisy == sp_valid:
        return False
    if noisy_pred.modality == "audio" and noisy_pred.audio_segment_stats is not None:
        seg = noisy_pred.audio_segment_stats
        if seg.usable_non_silent_segments >= 2 and seg.segment_disagreement_score <= 0.25 and conf >= 0.60 and margin >= 0.35 and cos_dist < 0.23:
            return valid_os.assessment in {"KNOWN", "AMBIGUOUS"}
    return conf >= 0.68 and margin >= 0.45 and cos_dist < 0.23 and valid_os.assessment in {"KNOWN", "AMBIGUOUS"}


def fuse_predictions(
    image_pred: ModalityPrediction | None = None,
    image_open_set: OpenSetDecision | None = None,
    audio_pred: ModalityPrediction | None = None,
    audio_open_set: OpenSetDecision | None = None,
    ecology: EcologicalSummary | None = None,
) -> FusionDecision:
    """Perform quality-aware decision fusion across present modalities and ecology.

    Handles: agreeing modalities, disagreeing modalities, one poor-quality modality,
    missing modality, dual uncertainty, potential unfamiliar signals, background noise,
    and insufficient evidence without blindly averaging confidences.
    """
    present: list[str] = []
    missing: list[str] = []
    if image_pred is not None and image_pred.status == "OK" and image_open_set is not None:
        present.append("image")
    else:
        missing.append("image")
    if audio_pred is not None and audio_pred.status == "OK" and audio_open_set is not None:
        present.append("audio")
    else:
        missing.append("audio")

    notes: list[str] = []

    # Case 0: No valid media input
    if not present:
        notes.append("No readable image or audio modality available.")
        return FusionDecision(
            assessment="INSUFFICIENT_EVIDENCE",
            confidence=0.0,
            uncertainty_entropy=math.log(10.0),
            uncertainty_margin=0.0,
            evidence_agreement="NO_VALID_MEDIA",
            modalities_present=[],
            modalities_missing=["image", "audio"],
            fusion_notes=notes,
        )

    # Case 1: Single-modality observation (image-only or audio-only)
    if len(present) == 1:
        is_img = present[0] == "image"
        p = image_pred if is_img else audio_pred
        dec = image_open_set if is_img else audio_open_set
        assert p is not None and dec is not None
        agreement = "SINGLE_MODALITY_IMAGE_ONLY" if is_img else "SINGLE_MODALITY_AUDIO_ONLY"
        mod_word = "photograph" if is_img else "audio recording"
        other_word = "audio recording" if is_img else "photograph"
        notes.append(f"Evaluated {mod_word} alone because no {other_word} was supplied.")

        assessment = dec.assessment
        if ecology is not None:
            if ecology.interpretation == "UNUSUAL" and assessment == "KNOWN":
                assessment = "AMBIGUOUS"
                agreement = f"{agreement}_ECOLOGY_CONFLICT"
                notes.append(
                    "Downgraded to ambiguous because regional ecology records flagged an unusual location or season."
                )
            elif ecology.interpretation == "INSUFFICIENT_EVIDENCE":
                notes.append("Regional ecological coverage was insufficient and applied no negative penalty.")

        return FusionDecision(
            assessment=assessment,
            candidate_species=p.predicted_species,
            common_name=p.common_name,
            scientific_name=p.scientific_name,
            confidence=round(float(p.calibrated_confidence or 0.0), 4),
            uncertainty_entropy=round(float(p.entropy or 0.0), 4),
            uncertainty_margin=round(float(p.margin_top1_vs_top2 or 0.0), 4),
            evidence_agreement=agreement,
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # Case 2: Both image and audio are present
    assert image_pred is not None and image_open_set is not None
    assert audio_pred is not None and audio_open_set is not None

    w_img = _quality_weight(image_pred, image_open_set)
    w_aud = _quality_weight(audio_pred, audio_open_set)
    img_lbl = image_open_set.assessment
    aud_lbl = audio_open_set.assessment
    img_sp = image_pred.predicted_species
    aud_sp = audio_pred.predicted_species
    c_img = float(image_pred.calibrated_confidence or 0.0)
    c_aud = float(audio_pred.calibrated_confidence or 0.0)

    # 2a. Both insufficient evidence
    if img_lbl == "INSUFFICIENT_EVIDENCE" and aud_lbl == "INSUFFICIENT_EVIDENCE":
        notes.append("Both image and audio signals failed quality/usability gates.")
        return FusionDecision(
            assessment="INSUFFICIENT_EVIDENCE",
            confidence=0.0,
            uncertainty_entropy=math.log(10.0),
            uncertainty_margin=0.0,
            evidence_agreement="BOTH_INSUFFICIENT",
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # 2b. One modality is NOISE/INSUFFICIENT while the other carries biological wildlife evidence
    if img_lbl in {"NOISE", "INSUFFICIENT_EVIDENCE"} and aud_lbl not in {"NOISE", "INSUFFICIENT_EVIDENCE"}:
        img_reason = image_open_set.reasons[0] if image_open_set.reasons else "unusable visual quality"
        notes.append(
            f"Photograph was excluded ({img_reason}); identification rests on the audio recording "
            f"({audio_pred.common_name or aud_sp}, {c_aud * 100:.1f}%)."
        )
        final_lbl = aud_lbl
        if ecology is not None and ecology.interpretation == "UNUSUAL" and final_lbl == "KNOWN":
            final_lbl = "AMBIGUOUS"
            notes.append("Downgraded audio match to ambiguous due to regional ecological mismatch.")
        return FusionDecision(
            assessment=final_lbl,
            candidate_species=audio_pred.predicted_species,
            common_name=audio_pred.common_name,
            scientific_name=audio_pred.scientific_name,
            confidence=round(c_aud, 4),
            uncertainty_entropy=round(float(audio_pred.entropy or 0.0), 4),
            uncertainty_margin=round(float(audio_pred.margin_top1_vs_top2 or 0.0), 4),
            evidence_agreement="AUDIO_VALID_IMAGE_NON_BIOLOGICAL",
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    if aud_lbl in {"NOISE", "INSUFFICIENT_EVIDENCE"} and img_lbl not in {"NOISE", "INSUFFICIENT_EVIDENCE"}:
        if _is_borderline_noise_biological_conflict(audio_pred, audio_open_set, image_pred, image_open_set):
            s_img = _modality_strength(image_pred, image_open_set)
            s_aud = _modality_strength(audio_pred, audio_open_set)
            lead = audio_pred if s_aud > s_img else image_pred
            notes.append(
                f"Audio carried borderline noise cues yet showed a coherent biological call for "
                f"{audio_pred.common_name or aud_sp} ({c_aud * 100:.1f}%), conflicting with the photograph "
                f"prediction {image_pred.common_name or img_sp} ({c_img * 100:.1f}%); flagged as ambiguous for review."
            )
            return FusionDecision(
                assessment="AMBIGUOUS",
                candidate_species=lead.predicted_species,
                common_name=lead.common_name,
                scientific_name=lead.scientific_name,
                confidence=round(float(lead.calibrated_confidence or 0.0) * 0.70, 4),
                uncertainty_entropy=round(max(float(image_pred.entropy or 0.0), float(audio_pred.entropy or 0.0)), 4),
                uncertainty_margin=0.0,
                evidence_agreement="CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE",
                modalities_present=present,  # type: ignore[arg-type]
                modalities_missing=missing,  # type: ignore[arg-type]
                fusion_notes=notes,
            )

        aud_reason = audio_open_set.reasons[0] if audio_open_set.reasons else "non-biological acoustic profile"
        notes.append(
            f"Audio recording was excluded ({aud_reason}); identification rests on the photograph "
            f"({image_pred.common_name or img_sp}, {c_img * 100:.1f}%)."
        )
        final_lbl = img_lbl
        if ecology is not None and ecology.interpretation == "UNUSUAL" and final_lbl == "KNOWN":
            final_lbl = "AMBIGUOUS"
            notes.append("Downgraded image match to ambiguous due to regional ecological mismatch.")
        return FusionDecision(
            assessment=final_lbl,
            candidate_species=image_pred.predicted_species,
            common_name=image_pred.common_name,
            scientific_name=image_pred.scientific_name,
            confidence=round(c_img, 4),
            uncertainty_entropy=round(float(image_pred.entropy or 0.0), 4),
            uncertainty_margin=round(float(image_pred.margin_top1_vs_top2 or 0.0), 4),
            evidence_agreement="IMAGE_VALID_AUDIO_NON_BIOLOGICAL",
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # 2c. Noise consensus
    if img_lbl == "NOISE" and aud_lbl == "NOISE":
        notes.append("Both modalities exhibit noise/non-biological signatures.")
        return FusionDecision(
            assessment="NOISE",
            candidate_species=None,
            confidence=round(max(c_img, c_aud), 4),
            uncertainty_entropy=round(0.5 * (float(image_pred.entropy or 0.0) + float(audio_pred.entropy or 0.0)), 4),
            uncertainty_margin=0.0,
            evidence_agreement="AGREE_NOISE",
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # 2d. Both detect POTENTIALLY_UNFAMILIAR
    if img_lbl == "POTENTIALLY_UNFAMILIAR" and aud_lbl == "POTENTIALLY_UNFAMILIAR":
        notes.append(
            "Both visual and acoustic models flag out-of-distribution/unfamiliar characteristics; "
            "requires specialist verification without automatic species naming."
        )
        lead = image_pred if (c_img * w_img >= c_aud * w_aud) else audio_pred
        return FusionDecision(
            assessment="POTENTIALLY_UNFAMILIAR",
            candidate_species=lead.predicted_species,
            common_name=lead.common_name,
            scientific_name=lead.scientific_name,
            confidence=round(max(c_img, c_aud), 4),
            uncertainty_entropy=round(max(float(image_pred.entropy or 0.0), float(audio_pred.entropy or 0.0)), 4),
            uncertainty_margin=round(min(float(image_pred.margin_top1_vs_top2 or 0.0), float(audio_pred.margin_top1_vs_top2 or 0.0)), 4),
            evidence_agreement="AGREE_POTENTIALLY_UNFAMILIAR",
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # 2e. One modality POTENTIALLY_UNFAMILIAR and the other AMBIGUOUS/KNOWN
    if "POTENTIALLY_UNFAMILIAR" in {img_lbl, aud_lbl}:
        unfam_p = image_pred if img_lbl == "POTENTIALLY_UNFAMILIAR" else audio_pred
        other_p = audio_pred if img_lbl == "POTENTIALLY_UNFAMILIAR" else image_pred
        other_lbl = aud_lbl if img_lbl == "POTENTIALLY_UNFAMILIAR" else img_lbl
        other_w = w_aud if img_lbl == "POTENTIALLY_UNFAMILIAR" else w_img
        unfam_w = w_img if img_lbl == "POTENTIALLY_UNFAMILIAR" else w_aud

        if other_lbl == "KNOWN" and other_w > unfam_w and float(other_p.calibrated_confidence or 0.0) >= 0.78:
            notes.append(
                f"Degraded {unfam_p.modality} signal flagged unfamiliar while clear {other_p.modality} evidence "
                f"strongly supported {other_p.common_name or other_p.predicted_species}; held as ambiguous for review."
            )
            return FusionDecision(
                assessment="AMBIGUOUS",
                candidate_species=other_p.predicted_species,
                common_name=other_p.common_name,
                scientific_name=other_p.scientific_name,
                confidence=round(float(other_p.calibrated_confidence or 0.0) * 0.85, 4),
                uncertainty_entropy=round(float(other_p.entropy or 0.0), 4),
                uncertainty_margin=round(float(other_p.margin_top1_vs_top2 or 0.0), 4),
                evidence_agreement="CONFLICT_KNOWN_VS_UNFAMILIAR",
                modalities_present=present,  # type: ignore[arg-type]
                modalities_missing=missing,  # type: ignore[arg-type]
                fusion_notes=notes,
            )

        notes.append(
            f"{unfam_p.modality.title()} showed unfamiliar characteristics while {other_p.modality} was uncertain/ambiguous; "
            "escalated as potentially unfamiliar for specialist taxonomic verification."
        )
        return FusionDecision(
            assessment="POTENTIALLY_UNFAMILIAR",
            candidate_species=unfam_p.predicted_species,
            common_name=unfam_p.common_name,
            scientific_name=unfam_p.scientific_name,
            confidence=round(float(unfam_p.calibrated_confidence or 0.0), 4),
            uncertainty_entropy=round(float(unfam_p.entropy or 0.0), 4),
            uncertainty_margin=round(float(unfam_p.margin_top1_vs_top2 or 0.0), 4),
            evidence_agreement="UNFAMILIAR_FLAGGED_IN_ONE_MODALITY",
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # 2f. Both modalities agree on the same species!
    if img_sp == aud_sp:
        # Quality-weighted probabilistic combination instead of naive mean
        denom = max(w_img + w_aud, 1e-6)
        fused_conf = (w_img * c_img + w_aud * c_aud) / denom
        # Agreement bonus only when both modalities are non-poor and confident
        if img_lbl == "KNOWN" and aud_lbl == "KNOWN":
            assessment = "KNOWN"
            agreement = "AGREE_KNOWN"
            fused_conf = min(0.9999, 1.0 - (1.0 - c_img) * (1.0 - c_aud) ** 0.5)
            notes.append(
                f"Photograph and audio recording independently agreed on {image_pred.common_name or img_sp} "
                "with strong calibrated confidence."
            )
        elif "KNOWN" in {img_lbl, aud_lbl}:
            # One KNOWN + one AMBIGUOUS on same species -> corroboration raises confidence cautiously
            assessment = "KNOWN" if fused_conf >= 0.65 and min(w_img, w_aud) >= 0.70 else "AMBIGUOUS"
            agreement = "AGREE_SPECIES_MIXED_CERTAINTY"
            notes.append(
                f"Both modalities favored {image_pred.common_name or img_sp} with uneven certainty "
                f"(quality-weighted confidence {fused_conf * 100:.1f}%)."
            )
        else:
            assessment = "AMBIGUOUS"
            agreement = "AGREE_SPECIES_BOTH_UNCERTAIN"
            notes.append(
                f"Both modalities leaned toward {image_pred.common_name or img_sp} but remained uncertain "
                f"({c_img * 100:.1f}% image, {c_aud * 100:.1f}% audio)."
            )

        if ecology is not None:
            if ecology.interpretation == "UNUSUAL" and assessment == "KNOWN":
                assessment = "AMBIGUOUS"
                agreement = "AGREE_SPECIES_ECOLOGY_CONFLICT"
                notes.append("Downgraded to ambiguous because regional GBIF ecology records flagged an anomaly here.")
            elif ecology.interpretation == "INSUFFICIENT_EVIDENCE":
                notes.append("Regional ecological coverage was insufficient and applied no negative penalty.")

        return FusionDecision(
            assessment=assessment,
            candidate_species=img_sp,
            common_name=image_pred.common_name,
            scientific_name=image_pred.scientific_name,
            confidence=round(float(fused_conf), 4),
            uncertainty_entropy=round(
                (w_img * float(image_pred.entropy or 0.0) + w_aud * float(audio_pred.entropy or 0.0)) / denom, 4
            ),
            uncertainty_margin=round(
                (w_img * float(image_pred.margin_top1_vs_top2 or 0.0) + w_aud * float(audio_pred.margin_top1_vs_top2 or 0.0)) / denom,
                4,
            ),
            evidence_agreement=agreement,
            modalities_present=present,  # type: ignore[arg-type]
            modalities_missing=missing,  # type: ignore[arg-type]
            fusion_notes=notes,
        )

    # 2g. Modalities disagree on species (img_sp != aud_sp)
    # Never select winner solely by raw softmax across differently calibrated models;
    # combine quality weight, calibrated confidence, top1-top2 margin, and low entropy.
    score_img = _modality_strength(image_pred, image_open_set)
    score_aud = _modality_strength(audio_pred, audio_open_set)
    lead = image_pred if score_img >= score_aud else audio_pred
    other = audio_pred if lead.modality == "image" else image_pred

    img_reliable = (img_lbl == "KNOWN" and image_pred.quality.severity in {"OK", "CAUTION"}) or (
        c_img >= 0.75 and float(image_pred.margin_top1_vs_top2 or 0.0) >= 0.45 and image_pred.quality.severity == "OK"
    )
    aud_seg_disagree = (
        float(audio_pred.audio_segment_stats.segment_disagreement_score)
        if audio_pred.audio_segment_stats is not None
        else 0.0
    )
    aud_reliable = (aud_lbl == "KNOWN" and audio_pred.quality.severity in {"OK", "CAUTION"}) or (
        c_aud >= 0.75
        and float(audio_pred.margin_top1_vs_top2 or 0.0) >= 0.45
        and audio_pred.quality.severity == "OK"
        and aud_seg_disagree < 0.50
    )
    img_weak = image_pred.quality.severity == "POOR" or (img_lbl == "AMBIGUOUS" and c_img < 0.65)
    aud_weak = audio_pred.quality.severity == "POOR" or (aud_lbl == "AMBIGUOUS" and c_aud < 0.65) or aud_seg_disagree >= 0.50

    one_strong_one_weak = (aud_reliable and img_weak) or (img_reliable and aud_weak)
    if one_strong_one_weak:
        lead = audio_pred if (aud_reliable and img_weak) else image_pred
        other = image_pred if lead.modality == "audio" else audio_pred
        notes.append(
            f"Visual and acoustic predictions disagreed (photo: {image_pred.common_name or img_sp}, "
            f"{image_pred.quality.severity.lower()} quality; audio: {audio_pred.common_name or aud_sp}, "
            f"{audio_pred.quality.severity.lower()} quality). Clearer {lead.modality} evidence favored "
            f"{lead.common_name or lead.predicted_species} over weaker {other.modality} evidence while "
            "keeping the case ambiguous for review."
        )
        agreement = "DISAGREE_QUALITY_WEIGHTED"
        fused_conf = round(float(lead.calibrated_confidence or 0.0) * 0.85, 4)
    else:
        notes.append(
            f"Cross-modal disagreement: photograph indicated {image_pred.common_name or img_sp} ({c_img * 100:.1f}%) "
            f"while audio indicated {audio_pred.common_name or aud_sp} ({c_aud * 100:.1f}%); "
            "may reflect a multi-species scene or difficult lighting/acoustics, so expert confirmation is required."
        )
        agreement = "DISAGREE_MULTIMODAL"
        fused_conf = round(float(lead.calibrated_confidence or 0.0) * 0.65, 4)

    return FusionDecision(
        assessment="AMBIGUOUS",
        candidate_species=lead.predicted_species,
        common_name=lead.common_name,
        scientific_name=lead.scientific_name,
        confidence=fused_conf,
        uncertainty_entropy=round(max(float(image_pred.entropy or 0.0), float(audio_pred.entropy or 0.0)), 4),
        uncertainty_margin=0.0,
        evidence_agreement=agreement,
        modalities_present=present,  # type: ignore[arg-type]
        modalities_missing=missing,  # type: ignore[arg-type]
        fusion_notes=notes,
    )
