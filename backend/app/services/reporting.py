"""Downloadable branded PDF wildlife investigation report generator (ReportLab)."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_investigation_pdf(
    result_dict: dict[str, Any],
    *,
    location_name: str | None = None,
    observation_timestamp: str | None = None,
    user_notes: str | None = None,
    created_at_iso: str | None = None,
) -> bytes:
    """Render an offline scientific PDF investigation report from a stored InvestigationResult."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"ECHOES Investigation Report - {result_dict.get('observation_id', '')}",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "EchoesTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1a365d"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "EchoesSub",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#4a5568"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "EchoesH2",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#2b6cb0"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle("EchoesBody", parent=styles["Normal"], fontSize=9.5, leading=13)
    disclaimer_style = ParagraphStyle(
        "EchoesDisclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#742a2a"),
        backColor=colors.HexColor("#fff5f5"),
        borderPadding=6,
    )

    story: list[Any] = []
    obs_id = str(result_dict.get("observation_id", "unknown"))
    assess = str(result_dict.get("assessment", "AMBIGUOUS"))
    cand_sp = result_dict.get("candidate_species") or "Unresolved"
    common = result_dict.get("common_name") or "Unresolved"
    sci = result_dict.get("scientific_name") or "N/A"
    conf = float(result_dict.get("confidence", 0.0))
    ent = float(result_dict.get("uncertainty_entropy", 0.0))
    margin = float(result_dict.get("uncertainty_margin", 0.0))
    priority = str(result_dict.get("investigation_priority", "MEDIUM"))
    action = str(result_dict.get("recommended_next_action", "EXPERT_REVIEW"))

    story.append(Paragraph("ECHOES — Multimodal Biodiversity Investigation Report", title_style))
    story.append(
        Paragraph(
            f"Ooty Hacks 2026 | Beyond the Canopy | Observation ID: <b>{obs_id}</b> | "
            f"Observed: {observation_timestamp or created_at_iso or 'Not specified'} | "
            f"Location: {location_name or 'Unspecified'}",
            sub_style,
        )
    )

    summary_rows = [
        ["Assessment Category", assess, "Investigation Priority", priority],
        ["Candidate Species", f"{common} ({cand_sp})", "Scientific Name", sci],
        ["Calibrated Confidence", f"{conf:.4f}", "Entropy / Margin", f"{ent:.4f} / {margin:.4f}"],
        ["Evidence Agreement", str(result_dict.get("evidence_agreement", "N/A")), "Recommended Action", action],
    ]
    tbl = Table(summary_rows, colWidths=[1.45 * inch, 2.0 * inch, 1.45 * inch, 2.3 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#edf2f7")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#edf2f7")),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Scientific Explanation", h2_style))
    story.append(Paragraph(str(result_dict.get("explanation", "")), body_style))

    # Evidence breakdown per modality
    story.append(Paragraph("Multimodal Evidence Breakdown", h2_style))
    ev_rows = [["Modality", "Status / Open-Set", "Top Candidate", "Conf / Margin", "Cosine Dist / Quality"]]
    for mod_key, os_key in (("image_evidence", "image_open_set"), ("audio_evidence", "audio_open_set")):
        ev = result_dict.get(mod_key)
        os_dec = result_dict.get(os_key)
        if ev is None:
            ev_rows.append([mod_key.replace("_evidence", "").title(), "Not provided", "-", "-", "-"])
            continue
        os_lbl = os_dec.get("assessment", "-") if os_dec else "-"
        q_sev = (ev.get("quality") or {}).get("severity", "OK")
        ev_rows.append(
            [
                mod_key.replace("_evidence", "").title(),
                f"{ev.get('status')} / {os_lbl}",
                f"{ev.get('common_name') or '-'} ({ev.get('predicted_species') or '-'})",
                f"{float(ev.get('calibrated_confidence') or 0.0):.3f} / {float(ev.get('margin_top1_vs_top2') or 0.0):.3f}",
                f"{float(ev.get('prototype_cosine_distance') or 0.0):.4f} / {q_sev}",
            ]
        )
    ev_tbl = Table(ev_rows, colWidths=[0.9 * inch, 1.65 * inch, 1.85 * inch, 1.25 * inch, 1.55 * inch])
    ev_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ev_tbl)

    # Ecological Assessment
    eco = result_dict.get("ecological_plausibility")
    story.append(Paragraph("Ecological Plausibility Assessment (GBIF Reference)", h2_style))
    if eco:
        story.append(
            Paragraph(
                f"Interpretation: <b>{eco.get('interpretation')}</b> | "
                f"Geographic: {eco.get('geographic_support')} | Seasonal: {eco.get('seasonal_support')} | "
                f"Elevation: {eco.get('elevation_compatibility')} | Habitat: {eco.get('habitat_support')} | "
                f"Cleaned GBIF Records: {eco.get('reference_sample_size', 0)}",
                body_style,
            )
        )
    else:
        story.append(
            Paragraph(
                "Ecological lookup skipped or unavailable (no known candidate or coordinates omitted); "
                "missing reference coverage never implies biological anomaly.",
                body_style,
            )
        )

    if user_notes:
        story.append(Paragraph("Observer Field Notes", h2_style))
        story.append(Paragraph(str(user_notes), body_style))

    # Provenance & Scientific Caution
    prov = result_dict.get("model_and_threshold_provenance") or {}
    story.append(Paragraph("Model Provenance & Limitations", h2_style))
    story.append(
        Paragraph(
            f"Image Checkpoint: {prov.get('image_checkpoint', 'N/A')} (T={prov.get('image_temperature', 'N/A')}) | "
            f"Audio Checkpoint: {prov.get('audio_checkpoint', 'N/A')} (T={prov.get('audio_temperature', 'N/A')}) | "
            f"Explanation Source: {result_dict.get('explanation_source', 'deterministic_evidence_engine_v1')}. "
            "Model predictions cover 10 baseline Western Ghats/Nilgiris species only; environmental noise rules "
            "and multi-species acoustic overlap remain subject to human verification.",
            body_style,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>SCIENTIFIC INTEGRITY NOTICE:</b> Automated classification into POTENTIALLY_UNFAMILIAR or AMBIGUOUS "
            "is a triage signal only. ECHOES never claims confirmed discovery of a new or undescribed species "
            "without independent taxonomic verification by qualified biologists.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
