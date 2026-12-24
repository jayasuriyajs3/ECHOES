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
    return w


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
        notes.append(f"Operating in {agreement}; counterpart modality was not supplied.")

        assessment = dec.assessment
        if ecology is not None:
            if ecology.interpretation == "UNUSUAL" and assessment == "KNOWN":
                assessment = "AMBIGUOUS"
                agreement = f"{agreement}_ECOLOGY_CONFLICT"
                notes.append(
                    "Downgraded KNOWN -> AMBIGUOUS because GBIF ecological lookup flagged UNUSUAL inside surveyed coverage."
                )
            elif ecology.interpretation == "INSUFFICIENT_EVIDENCE":
                notes.append("Ecological reference coverage insufficient/unavailable; preserved without negative penalty.")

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
        notes.append(f"Image modality classified as {img_lbl}; relying on valid audio evidence ({aud_sp}, {aud_lbl}).")
        final_lbl = aud_lbl
        if ecology is not None and ecology.interpretation == "UNUSUAL" and final_lbl == "KNOWN":
            final_lbl = "AMBIGUOUS"
            notes.append("Downgraded audio KNOWN -> AMBIGUOUS due to ecological UNUSUAL conflict.")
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
        notes.append(f"Audio modality classified as {aud_lbl}; relying on valid image evidence ({img_sp}, {img_lbl}).")
        final_lbl = img_lbl
        if ecology is not None and ecology.interpretation == "UNUSUAL" and final_lbl == "KNOWN":
            final_lbl = "AMBIGUOUS"
            notes.append("Downgraded image KNOWN -> AMBIGUOUS due to ecological UNUSUAL conflict.")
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
            # Clean strong known confirmation overrides a poor-quality unfamiliar trigger -> AMBIGUOUS review
            notes.append(
                f"One degraded modality flagged unfamiliar while clean {other_p.modality} strongly predicted {other_p.predicted_species}; routing to AMBIGUOUS."
            )
            return FusionDecision(
                assessment="AMBIGUOUS",
                candidate_species=other_p.predicted_species,
                common_name=other_p.common_name,
                scientific_name=other_p.scientific_name,
                confidence=round(float(other_p.calibrated_confidence or 0.0), 4),
                uncertainty_entropy=round(float(other_p.entropy or 0.0), 4),
                uncertainty_margin=round(float(other_p.margin_top1_vs_top2 or 0.0), 4),
                evidence_agreement="CONFLICT_KNOWN_VS_UNFAMILIAR",
                modalities_present=present,  # type: ignore[arg-type]
                modalities_missing=missing,  # type: ignore[arg-type]
                fusion_notes=notes,
            )

        notes.append(
            f"{unfam_p.modality.title()} flagged POTENTIALLY_UNFAMILIAR while {other_p.modality} was {other_lbl}; "
            "preserving unfamiliar alert for specialist verification."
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
            notes.append(f"Image and audio independently agree on {img_sp} with strong calibrated confidence.")
        elif "KNOWN" in {img_lbl, aud_lbl}:
            # One KNOWN + one AMBIGUOUS on same species -> corroboration raises confidence cautiously
            assessment = "KNOWN" if fused_conf >= 0.65 and min(w_img, w_aud) >= 0.70 else "AMBIGUOUS"
            agreement = "AGREE_SPECIES_MIXED_CERTAINTY"
            notes.append(
                f"Both modalities select {img_sp} ({img_lbl} / {aud_lbl}); quality-weighted confidence={fused_conf:.3f}."
            )
        else:
            assessment = "AMBIGUOUS"
            agreement = "AGREE_SPECIES_BOTH_UNCERTAIN"
            notes.append(f"Both modalities rank {img_sp} top-1 yet remain uncertain ({c_img:.3f}, {c_aud:.3f}).")

        if ecology is not None:
            if ecology.interpretation == "UNUSUAL" and assessment == "KNOWN":
                assessment = "AMBIGUOUS"
                agreement = "AGREE_SPECIES_ECOLOGY_CONFLICT"
                notes.append("Downgraded KNOWN -> AMBIGUOUS due to ecological UNUSUAL conflict in surveyed area.")
            elif ecology.interpretation == "INSUFFICIENT_EVIDENCE":
                notes.append("Ecological reference coverage insufficient; no penalty applied.")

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
    score_img = c_img * w_img
    score_aud = c_aud * w_aud
    lead = image_pred if score_img >= score_aud else audio_pred

    # Check if one modality has poor quality while the other is clean & strong
    one_poor_one_clean = (
        (image_pred.quality.severity == "POOR" and audio_pred.quality.severity == "OK" and aud_lbl == "KNOWN")
        or (audio_pred.quality.severity == "POOR" and image_pred.quality.severity == "OK" and img_lbl == "KNOWN")
    )
    if one_poor_one_clean:
        notes.append(
            f"Modalities disagree (image={img_sp} [{image_pred.quality.severity}], audio={aud_sp} [{audio_pred.quality.severity}]); "
            f"quality-aware fusion favors clean {lead.modality} prediction ({lead.predicted_species}) while flagging AMBIGUOUS for review."
        )
        agreement = "DISAGREE_QUALITY_WEIGHTED"
    else:
        notes.append(
            f"Genuine cross-modal conflict: image predicts {img_sp} ({c_img:.3f}) while audio predicts {aud_sp} ({c_aud:.3f}); "
            "possible multi-species scene or visual/acoustic misidentification."
        )
        agreement = "DISAGREE_MULTIMODAL"

    return FusionDecision(
        assessment="AMBIGUOUS",
        candidate_species=lead.predicted_species,
        common_name=lead.common_name,
        scientific_name=lead.scientific_name,
        confidence=round(float(lead.calibrated_confidence or 0.0), 4),
        uncertainty_entropy=round(max(float(image_pred.entropy or 0.0), float(audio_pred.entropy or 0.0)), 4),
        uncertainty_margin=0.0,
        evidence_agreement=agreement,
        modalities_present=present,  # type: ignore[arg-type]
        modalities_missing=missing,  # type: ignore[arg-type]
        fusion_notes=notes,
    )
