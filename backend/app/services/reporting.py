"""Professional A4 scientific wildlife investigation PDF dossier generator (ReportLab)."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.services.presentation import (
    format_ecological_summary_prose,
    format_explanation_source,
    format_recommendation,
    has_cross_modal_disagreement,
    is_margin_applicable,
    present_investigation_outcome,
)

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_X = 16 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

FOREST_GREEN = colors.HexColor("#1B5E3F")
FOREST_DARK = colors.HexColor("#16241B")
FOREST_LIGHT = colors.HexColor("#E6F2EC")
FOREST_BORDER = colors.HexColor("#B7DBC8")
SLATE_TEXT = colors.HexColor("#334439")
MUTED_TEXT = colors.HexColor("#516256")
TABLE_HEADER_BG = colors.HexColor("#F1F5F0")
GRID_BORDER = colors.HexColor("#CBD5E1")
CARD_BG = colors.HexColor("#F8FAF6")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_TEXT = colors.HexColor("#92400E")
VIOLET_BG = colors.HexColor("#F5F3FF")
VIOLET_BORDER = colors.HexColor("#C4B5FD")
VIOLET_TEXT = colors.HexColor("#5B21B6")


class _NumberedCanvas(canvas.Canvas):
    """Two-pass canvas adding crisp running header bar and 'Page X of Y' footer."""

    def __init__(self, *args: Any, observation_id: str = "", generated_iso: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._obs_id = observation_id
        self._gen_iso = generated_iso

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        self.saveState()
        # Subtle top rule on continuation pages
        if page_num > 1:
            self.setStrokeColor(FOREST_BORDER)
            self.setLineWidth(0.75)
            self.line(MARGIN_X, PAGE_HEIGHT - 14 * mm, PAGE_WIDTH - MARGIN_X, PAGE_HEIGHT - 14 * mm)
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(FOREST_GREEN)
            self.drawString(MARGIN_X, PAGE_HEIGHT - 12 * mm, "ECHOES — Multimodal Biodiversity Investigation Report")
            self.setFont("Helvetica", 8)
            self.setFillColor(MUTED_TEXT)
            self.drawRightString(PAGE_WIDTH - MARGIN_X, PAGE_HEIGHT - 12 * mm, f"Observation {self._obs_id}")

        # Footer on every page
        self.setStrokeColor(GRID_BORDER)
        self.setLineWidth(0.6)
        self.line(MARGIN_X, 14 * mm, PAGE_WIDTH - MARGIN_X, 14 * mm)
        self.setFont("Helvetica", 7.8)
        self.setFillColor(MUTED_TEXT)
        self.drawString(MARGIN_X, 9.5 * mm, "ECHOES | Scientific Investigation Report")
        self.drawCentredString(PAGE_WIDTH / 2.0, 9.5 * mm, f"Observation ID: {self._obs_id}")
        self.drawRightString(PAGE_WIDTH - MARGIN_X, 9.5 * mm, f"Page {page_num} of {total_pages}")
        self.restoreState()


def _safe_text(val: Any, fallback: str = "Not available") -> str:
    if val is None:
        return escape(fallback)
    txt = str(val).strip()
    return escape(txt if txt else fallback)


def _assessment_colors(assessment: str) -> tuple[colors.Color, colors.Color]:
    if assessment == "KNOWN":
        return colors.HexColor("#DCFCE7"), colors.HexColor("#166534")
    if assessment == "POTENTIALLY_UNFAMILIAR":
        return VIOLET_BG, VIOLET_TEXT
    if assessment == "AMBIGUOUS":
        return AMBER_BG, AMBER_TEXT
    if assessment == "NOISE":
        return colors.HexColor("#F1F5F9"), colors.HexColor("#475569")
    return colors.HexColor("#DBEAFE"), colors.HexColor("#1E40AF")


def _build_top3_chart(
    title: str,
    candidates: list[dict[str, Any]],
    bar_color: colors.Color,
    width: float = CONTENT_WIDTH,
) -> Drawing:
    """Native ReportLab vector bar chart for top-3 calibrated probabilities."""
    row_h = 15
    top_pad = 18
    height = top_pad + len(candidates) * row_h + 6
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=CARD_BG, strokeColor=GRID_BORDER, strokeWidth=0.5, rx=4, ry=4))
    d.add(String(8, height - 13, title, fontName="Helvetica-Bold", fontSize=8.5, fillColor=FOREST_DARK))

    label_w = 155
    pct_w = 46
    bar_max_w = max(60, width - label_w - pct_w - 16)
    for idx, cand in enumerate(candidates[:3]):
        y = height - top_pad - (idx + 1) * row_h + 3
        name = str(cand.get("common_name") or cand.get("species_code") or "Unknown")[:28]
        prob = max(0.0, min(1.0, float(cand.get("calibrated_prob") or 0.0)))
        d.add(String(8, y + 2, f"{idx + 1}. {name}", fontName="Helvetica", fontSize=8, fillColor=SLATE_TEXT))
        bar_x = 8 + label_w
        d.add(Rect(bar_x, y + 1, bar_max_w, 8, fillColor=colors.HexColor("#E2E8F0"), strokeColor=None, rx=2, ry=2))
        fill_w = max(2.0, prob * bar_max_w)
        d.add(Rect(bar_x, y + 1, fill_w, 8, fillColor=bar_color if idx == 0 else colors.HexColor("#8CB39E"), strokeColor=None, rx=2, ry=2))
        d.add(
            String(
                bar_x + bar_max_w + 6,
                y + 2,
                f"{prob * 100:.1f}%",
                fontName="Helvetica-Bold" if idx == 0 else "Helvetica",
                fontSize=8,
                fillColor=FOREST_DARK,
            )
        )
    return d


def _build_novelty_threshold_chart(
    modality: str,
    novelty_score: float,
    threshold: float,
    cos_dist: float,
    dist_threshold: float,
    width: float = CONTENT_WIDTH,
) -> Drawing:
    """Native vector gauge showing novelty score & cosine distance on explicit numeric scales."""
    height = 52
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=CARD_BG, strokeColor=GRID_BORDER, strokeWidth=0.5, rx=4, ry=4))
    d.add(
        String(
            8,
            height - 12,
            f"{modality.title()} Novelty & Prototype Distance (Numeric Reference Scales — Not Probabilities)",
            fontName="Helvetica-Bold",
            fontSize=8,
            fillColor=FOREST_DARK,
        )
    )
    max_nov = max(1.25, novelty_score * 1.15, threshold * 1.2)
    max_dist = max(1.0, cos_dist * 1.15, dist_threshold * 1.2)

    items = [
        ("Novelty Score", novelty_score, threshold, max_nov, colors.HexColor("#7C3AED"), 21),
        ("Cosine Distance", cos_dist, dist_threshold, max_dist, colors.HexColor("#D97706"), 6),
    ]
    bar_x = 112
    bar_w = max(80, width - bar_x - 135)
    for label, val, thr, scale_max, col, y in items:
        d.add(String(8, y + 2, label, fontName="Helvetica", fontSize=7.8, fillColor=SLATE_TEXT))
        d.add(Rect(bar_x, y + 1, bar_w, 8, fillColor=colors.HexColor("#E2E8F0"), strokeColor=None, rx=2, ry=2))
        val_w = max(2.0, min(bar_w, (val / scale_max) * bar_w))
        d.add(Rect(bar_x, y + 1, val_w, 8, fillColor=col, strokeColor=None, rx=2, ry=2))
        thr_x = bar_x + min(bar_w, (thr / scale_max) * bar_w)
        d.add(Line(thr_x, y - 1, thr_x, y + 11, strokeColor=FOREST_DARK, strokeWidth=1.2))
        status = "Above thr" if val >= thr else "Below thr"
        d.add(
            String(
                bar_x + bar_w + 6,
                y + 2,
                f"{val:.3f} (thr {thr:.3f}, {status})",
                fontName="Helvetica",
                fontSize=7.5,
                fillColor=SLATE_TEXT,
            )
        )
    return d


def _format_agreement_label(agreement: str | None) -> str:
    labels = {
        "AGREE_KNOWN": "Visual & acoustic agreement",
        "AGREE_SPECIES_MIXED_CERTAINTY": "Same species (mixed certainty)",
        "AGREE_SPECIES_BOTH_UNCERTAIN": "Same candidate (both uncertain)",
        "AGREE_SPECIES_ECOLOGY_CONFLICT": "Sensor agreement (ecology conflict)",
        "AGREE_NOISE": "Both modalities rejected as noise",
        "AGREE_POTENTIALLY_UNFAMILIAR": "Both modalities flagged unfamiliar",
        "DISAGREE_MULTIMODAL": "Visual & acoustic disagreement",
        "DISAGREE_QUALITY_WEIGHTED": "Disagreement (quality-weighted review)",
        "CONFLICT_KNOWN_VS_UNFAMILIAR": "Known vs. unfamiliar conflict",
        "CONFLICT_BORDERLINE_AUDIO_NOISE_VS_IMAGE": "Borderline acoustic vs. visual conflict",
        "UNFAMILIAR_FLAGGED_IN_ONE_MODALITY": "Unfamiliar signal in one modality",
        "SINGLE_MODALITY_IMAGE_ONLY": "Single modality (photograph only)",
        "SINGLE_MODALITY_AUDIO_ONLY": "Single modality (audio only)",
        "SINGLE_MODALITY_IMAGE_ONLY_ECOLOGY_CONFLICT": "Photograph only (ecology conflict)",
        "SINGLE_MODALITY_AUDIO_ONLY_ECOLOGY_CONFLICT": "Audio only (ecology conflict)",
        "IMAGE_VALID_AUDIO_NON_BIOLOGICAL": "Photograph valid; audio excluded",
        "AUDIO_VALID_IMAGE_NON_BIOLOGICAL": "Audio valid; photograph excluded",
        "BOTH_INSUFFICIENT": "Both modalities insufficient",
        "NO_VALID_MEDIA": "No valid media",
    }
    if not agreement:
        return "Not available"
    return labels.get(agreement, agreement.replace("_", " ").capitalize())


def _truncate_clean(text: str, max_len: int = 28) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def _build_modal_comparison_chart(
    img_ev: dict[str, Any],
    aud_ev: dict[str, Any],
    width: float = CONTENT_WIDTH,
) -> Drawing:
    """Visual vs Acoustic calibrated confidence comparison chart."""
    height = 48
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, fillColor=CARD_BG, strokeColor=GRID_BORDER, strokeWidth=0.5, rx=4, ry=4))
    d.add(
        String(
            8,
            height - 12,
            "Visual vs. Acoustic Leading Candidate Comparison",
            fontName="Helvetica-Bold",
            fontSize=8.2,
            fillColor=FOREST_DARK,
        )
    )
    bar_x = 198
    bar_w = max(80, width - bar_x - 56)
    rows = [
        (
            f"Visual: {_truncate_clean(str(img_ev.get('common_name') or 'Unknown'), 26)}",
            float(img_ev.get("calibrated_confidence") or 0.0),
            FOREST_GREEN,
            19,
        ),
        (
            f"Acoustic: {_truncate_clean(str(aud_ev.get('common_name') or 'Unknown'), 26)}",
            float(aud_ev.get("calibrated_confidence") or 0.0),
            colors.HexColor("#0F766E"),
            5,
        ),
    ]
    for lbl, conf, col, y in rows:
        d.add(String(8, y + 2, lbl, fontName="Helvetica", fontSize=7.8, fillColor=SLATE_TEXT))
        d.add(Rect(bar_x, y + 1, bar_w, 8, fillColor=colors.HexColor("#E2E8F0"), strokeColor=None, rx=2, ry=2))
        d.add(Rect(bar_x, y + 1, max(2.0, conf * bar_w), 8, fillColor=col, strokeColor=None, rx=2, ry=2))
        d.add(String(bar_x + bar_w + 6, y + 2, f"{conf * 100:.1f}%", fontName="Helvetica-Bold", fontSize=7.8, fillColor=FOREST_DARK))
    return d


def generate_investigation_pdf(
    result_dict: dict[str, Any],
    *,
    location_name: str | None = None,
    observation_timestamp: str | None = None,
    user_notes: str | None = None,
    created_at_iso: str | None = None,
) -> bytes:
    """Render an A4 scientific wildlife investigation PDF dossier from an InvestigationResult dict."""
    buf = BytesIO()
    obs_id = str(result_dict.get("observation_id", "unknown"))
    generated_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    outcome = present_investigation_outcome(result_dict)

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"ECHOES Investigation Report - {obs_id}",
        author="ECHOES Biodiversity Discovery Platform",
    )

    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle(
        "EchoesCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=FOREST_DARK,
        splitLongWords=1,
    )
    cell_bold = ParagraphStyle(
        "EchoesCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=SLATE_TEXT,
    )
    header_title_style = ParagraphStyle(
        "EchoesBannerTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=colors.white,
        spaceAfter=2,
    )
    header_sub_style = ParagraphStyle(
        "EchoesBannerSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#DCFCE7"),
    )
    section_h_style = ParagraphStyle(
        "EchoesSectionH",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13.5,
        textColor=FOREST_GREEN,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    outcome_h_style = ParagraphStyle(
        "EchoesOutcomeH",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=FOREST_DARK,
        spaceAfter=2,
    )
    outcome_sub_style = ParagraphStyle(
        "EchoesOutcomeSub",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9.2,
        leading=12,
        textColor=MUTED_TEXT,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "EchoesBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12.5,
        textColor=SLATE_TEXT,
        splitLongWords=1,
    )
    caution_style = ParagraphStyle(
        "EchoesCaution",
        parent=body_style,
        fontSize=8.4,
        leading=11.5,
        textColor=VIOLET_TEXT,
    )
    disclaimer_style = ParagraphStyle(
        "EchoesDisclaimer",
        parent=body_style,
        fontSize=8.3,
        leading=11.5,
        textColor=colors.HexColor("#7F1D1D"),
    )

    def P(text_val: Any, style: ParagraphStyle = cell_style) -> Paragraph:
        return Paragraph(_safe_text(text_val, ""), style)

    def KVTable(rows: list[tuple[str, Any, str, Any]], widths: list[float] | None = None) -> Table:
        col_w = widths or [CONTENT_WIDTH * 0.21, CONTENT_WIDTH * 0.29, CONTENT_WIDTH * 0.21, CONTENT_WIDTH * 0.29]
        data = [[P(k1, cell_bold), P(v1), P(k2, cell_bold), P(v2)] for k1, v1, k2, v2 in rows]
        tbl = Table(data, colWidths=col_w, repeatRows=0)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), TABLE_HEADER_BG),
                    ("BACKGROUND", (2, 0), (2, -1), TABLE_HEADER_BG),
                    ("BOX", (0, 0), (-1, -1), 0.6, GRID_BORDER),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, GRID_BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return tbl

    story: list[Any] = []
    assess = str(result_dict.get("assessment", "AMBIGUOUS"))
    priority = str(result_dict.get("investigation_priority", "MEDIUM"))
    ent = float(result_dict.get("uncertainty_entropy") or 0.0)
    margin_val = result_dict.get("uncertainty_margin")
    margin_ok = is_margin_applicable(result_dict)
    margin_text = f"{float(margin_val):.3f}" if (margin_ok and isinstance(margin_val, (int, float))) else "Not applicable"

    # HEADER BANNER
    banner = Table(
        [
            [
                Paragraph("ECHOES — Multimodal Biodiversity Investigation Report", header_title_style),
            ],
            [
                Paragraph(
                    "Ooty Hacks 2026 &bull; Mission 02: Beyond the Canopy &bull; Scientific Field Investigation Dossier",
                    header_sub_style,
                ),
            ],
        ],
        colWidths=[CONTENT_WIDTH],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), FOREST_GREEN),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 6))

    meta_tbl = KVTable(
        [
            ("Observation ID", obs_id, "Assessment Category", f"{outcome['status_label']} ({assess})"),
            ("Observation Timestamp", observation_timestamp or created_at_iso or "Not specified", "Investigation Priority", priority),
            ("Report Generated", generated_iso, "Location", location_name or "Not specified"),
        ]
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 8))

    # SECTION 1 - INVESTIGATION OUTCOME
    badge_bg, _ = _assessment_colors(assess)
    s1_elements: list[Any] = [
        Paragraph("SECTION 1 &ndash; INVESTIGATION OUTCOME", section_h_style),
    ]
    outcome_box_rows: list[list[Any]] = [
        [Paragraph(_safe_text(outcome["primary_heading"]), outcome_h_style)],
        [Paragraph(_safe_text(outcome["secondary_heading"]), outcome_sub_style)],
    ]
    if outcome["closest_reference_text"] and assess in {"POTENTIALLY_UNFAMILIAR", "AMBIGUOUS"}:
        ref_lbl = "Closest Known Reference" if assess == "POTENTIALLY_UNFAMILIAR" else "Leading Candidate"
        outcome_box_rows.append(
            [Paragraph(f"<b>{ref_lbl}:</b> {_safe_text(outcome['closest_reference_text'])}", body_style)]
        )
    if outcome["caution_banner"]:
        outcome_box_rows.append([Paragraph(f"<b>Scientific Caution:</b> {_safe_text(outcome['caution_banner'])}", caution_style)])
    explanation_paras = [ln.strip() for ln in str(result_dict.get("explanation") or "").splitlines() if ln.strip()]
    if explanation_paras:
        outcome_box_rows.append([Paragraph(_safe_text(explanation_paras[0]), body_style)])

    outcome_box = Table(outcome_box_rows, colWidths=[CONTENT_WIDTH])
    outcome_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), badge_bg if assess != "NOISE" else CARD_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, FOREST_BORDER if assess == "KNOWN" else GRID_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    s1_elements.append(outcome_box)
    story.append(KeepTogether(s1_elements))

    # SECTION 2 - EVIDENCE SUMMARY
    img_ev = result_dict.get("image_evidence")
    aud_ev = result_dict.get("audio_evidence")
    img_os = result_dict.get("image_open_set")
    aud_os = result_dict.get("audio_open_set")

    if assess == "KNOWN":
        cand_label = "Candidate Species"
        cand_val = result_dict.get("common_name") or result_dict.get("candidate_species") or "Not available"
        sci_val = result_dict.get("scientific_name") or "Not available"
    elif assess == "POTENTIALLY_UNFAMILIAR":
        cand_label = "Closest Known Reference"
        cand_val = result_dict.get("common_name") or result_dict.get("candidate_species") or "Unresolved"
        sci_val = result_dict.get("scientific_name") or "Not established"
    elif assess == "AMBIGUOUS":
        cand_label = "Leading Candidate"
        cand_val = result_dict.get("common_name") or result_dict.get("candidate_species") or "Unresolved"
        sci_val = result_dict.get("scientific_name") or "Requires verification"
    else:
        cand_label = "Species Identification"
        cand_val = "None (rejected / insufficient)"
        sci_val = "Not applicable"

    qual_parts = []
    if isinstance(img_ev, dict):
        qual_parts.append(f"Visual: {(img_ev.get('quality') or {}).get('severity', 'OK')}")
    if isinstance(aud_ev, dict):
        qual_parts.append(f"Acoustic: {(aud_ev.get('quality') or {}).get('severity', 'OK')}")
    qual_summary = "; ".join(qual_parts) if qual_parts else "Not evaluated"

    s2_tbl = KVTable(
        [
            (cand_label, cand_val, "Scientific Name", sci_val),
            (outcome["confidence_label"], outcome["confidence_pct_text"], "Prediction Margin", margin_text),
            ("Prediction Entropy", f"{ent:.3f}", "Evidence Agreement", _format_agreement_label(result_dict.get("evidence_agreement"))),
            ("Signal Quality", qual_summary, "Decision Status", outcome["status_label"]),
        ]
    )
    story.append(KeepTogether([Paragraph("SECTION 2 &ndash; EVIDENCE SUMMARY", section_h_style), s2_tbl]))

    # SECTION 3 - VISUAL EVIDENCE
    s3_items: list[Any] = [Paragraph("SECTION 3 &ndash; VISUAL EVIDENCE", section_h_style)]
    if isinstance(img_ev, dict):
        qm = (img_ev.get("quality") or {}).get("metrics") or {}
        dims = f"{qm.get('width', '?')} x {qm.get('height', '?')} px"
        bright = f"{qm['brightness_mean']:.1f}" if isinstance(qm.get("brightness_mean"), (int, float)) else "N/A"
        blur = f"{qm['blur_laplacian_var']:.1f}" if isinstance(qm.get("blur_laplacian_var"), (int, float)) else "N/A"
        img_nov = img_os.get("novelty_score") if isinstance(img_os, dict) else None
        img_thr = (img_os.get("thresholds_used") or {}).get("unfam_novelty_min") if isinstance(img_os, dict) else None
        img_dist = img_ev.get("prototype_cosine_distance")
        img_dist_thr = (img_os.get("thresholds_used") or {}).get("unfam_dist_min") if isinstance(img_os, dict) else None

        s3_items.append(
            KVTable(
                [
                    ("Original Filename", img_ev.get("source_path") or "Uploaded image", "Image Dimensions", dims),
                    ("Brightness (Mean)", bright, "Blur Score (Laplacian)", blur),
                    ("Image Quality", (img_ev.get("quality") or {}).get("severity", "OK"), "Open-Set Decision", (img_os or {}).get("assessment", "N/A")),
                    (
                        "Prototype Cosine Dist.",
                        f"{float(img_dist):.4f}" if isinstance(img_dist, (int, float)) else "N/A",
                        "Novelty Score",
                        f"{float(img_nov):.3f} (thr {float(img_thr):.3f})" if isinstance(img_nov, (int, float)) and isinstance(img_thr, (int, float)) else "N/A",
                    ),
                ]
            )
        )
        top3_img = img_ev.get("top3_predictions") or []
        if top3_img:
            s3_items.append(Spacer(1, 5))
            cand_rows = [[P("Rank & Species", cell_bold), P("Scientific Name", cell_bold), P("Calibrated Prob.", cell_bold), P("Raw Prob.", cell_bold)]]
            for i, c in enumerate(top3_img[:3], start=1):
                cand_rows.append(
                    [
                        P(f"{i}. {c.get('common_name') or c.get('species_code')}"),
                        Paragraph(f"<i>{_safe_text(c.get('scientific_name') or '')}</i>", cell_style),
                        P(f"{float(c.get('calibrated_prob') or 0.0) * 100:.1f}%"),
                        P(f"{float(c.get('raw_prob') or 0.0) * 100:.1f}%"),
                    ]
                )
            ctbl = Table(cand_rows, colWidths=[CONTENT_WIDTH * 0.34, CONTENT_WIDTH * 0.34, CONTENT_WIDTH * 0.16, CONTENT_WIDTH * 0.16], repeatRows=1)
            ctbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEADER_BG),
                        ("BOX", (0, 0), (-1, -1), 0.6, GRID_BORDER),
                        ("INNERGRID", (0, 0), (-1, -1), 0.4, GRID_BORDER),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            s3_items.append(ctbl)
            s3_items.append(Spacer(1, 5))
            vis_chart_title = (
                "Rejected Visual Model Candidates (Technical Reference Only)"
                if (img_os or {}).get("assessment") == "NOISE" or assess == "NOISE"
                else "Visual Top-3 Calibrated Candidates"
            )
            s3_items.append(_build_top3_chart(vis_chart_title, top3_img, FOREST_GREEN))

        if isinstance(img_nov, (int, float)) and isinstance(img_thr, (int, float)) and isinstance(img_dist, (int, float)) and isinstance(img_dist_thr, (int, float)):
            s3_items.append(Spacer(1, 5))
            s3_items.append(_build_novelty_threshold_chart("visual", float(img_nov), float(img_thr), float(img_dist), float(img_dist_thr)))

        if isinstance(img_os, dict) and img_os.get("reasons"):
            s3_items.append(Spacer(1, 4))
            s3_items.append(Paragraph(f"<b>Visual Decision Rationale:</b> {_safe_text(' '.join(img_os['reasons']))}", body_style))
    else:
        s3_items.append(Paragraph("Photographic evidence was not supplied.", body_style))
    story.append(KeepTogether(s3_items[:3]))
    for extra in s3_items[3:]:
        story.append(extra)

    # SECTION 4 - ACOUSTIC EVIDENCE
    s4_items: list[Any] = [Paragraph("SECTION 4 &ndash; ACOUSTIC EVIDENCE", section_h_style)]
    if isinstance(aud_ev, dict):
        qm = (aud_ev.get("quality") or {}).get("metrics") or {}
        dur_txt = f"{qm['duration_sec']:.2f} s" if isinstance(qm.get("duration_sec"), (int, float)) else "Not available"
        cent_txt = f"{qm['spectral_centroid_hz']:.0f} Hz" if isinstance(qm.get("spectral_centroid_hz"), (int, float)) else "N/A"
        sil_txt = f"{qm['silence_pct']:.1f}%" if isinstance(qm.get("silence_pct"), (int, float)) else "N/A"
        seg = aud_ev.get("audio_segment_stats") or {}
        usable_seg = int(seg.get("usable_non_silent_segments") or 0)
        tot_seg = int(seg.get("total_segments") or 0)
        if usable_seg <= 1:
            seg_agree_txt = "One usable segment. Cross-segment consistency cannot be established."
        else:
            seg_agree_txt = f"{float(seg.get('segment_agreement_ratio') or 0.0) * 100:.0f}% across {usable_seg} segments"
        aud_nov = aud_os.get("novelty_score") if isinstance(aud_os, dict) else None
        aud_thr = (aud_os.get("thresholds_used") or {}).get("unfam_novelty_min") if isinstance(aud_os, dict) else None
        aud_dist = aud_ev.get("prototype_cosine_distance")
        aud_dist_thr = (aud_os.get("thresholds_used") or {}).get("unfam_dist_min") if isinstance(aud_os, dict) else None

        s4_items.append(
            KVTable(
                [
                    ("Original Filename", aud_ev.get("source_path") or "Uploaded audio", "Recording Duration", dur_txt),
                    ("Signal Quality", (aud_ev.get("quality") or {}).get("severity", "OK"), "Usable Segments", f"{usable_seg} / {tot_seg}" if tot_seg else "N/A"),
                    ("Segment Agreement", seg_agree_txt, "Spectral Centroid / Silence", f"{cent_txt} / {sil_txt}"),
                    (
                        "Open-Set Decision",
                        (aud_os or {}).get("assessment", "N/A"),
                        "Novelty Score",
                        f"{float(aud_nov):.3f} (thr {float(aud_thr):.3f})" if isinstance(aud_nov, (int, float)) and isinstance(aud_thr, (int, float)) else "N/A",
                    ),
                ]
            )
        )
        top3_aud = aud_ev.get("top3_predictions") or []
        if top3_aud:
            s4_items.append(Spacer(1, 5))
            cand_rows = [[P("Rank & Species", cell_bold), P("Scientific Name", cell_bold), P("Calibrated Prob.", cell_bold), P("Raw Prob.", cell_bold)]]
            for i, c in enumerate(top3_aud[:3], start=1):
                cand_rows.append(
                    [
                        P(f"{i}. {c.get('common_name') or c.get('species_code')}"),
                        Paragraph(f"<i>{_safe_text(c.get('scientific_name') or '')}</i>", cell_style),
                        P(f"{float(c.get('calibrated_prob') or 0.0) * 100:.1f}%"),
                        P(f"{float(c.get('raw_prob') or 0.0) * 100:.1f}%"),
                    ]
                )
            atbl = Table(cand_rows, colWidths=[CONTENT_WIDTH * 0.34, CONTENT_WIDTH * 0.34, CONTENT_WIDTH * 0.16, CONTENT_WIDTH * 0.16], repeatRows=1)
            atbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEADER_BG),
                        ("BOX", (0, 0), (-1, -1), 0.6, GRID_BORDER),
                        ("INNERGRID", (0, 0), (-1, -1), 0.4, GRID_BORDER),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            s4_items.append(atbl)
            s4_items.append(Spacer(1, 5))
            aud_chart_title = (
                "Rejected Acoustic Model Candidates (Technical Reference Only)"
                if (aud_os or {}).get("assessment") == "NOISE" or assess == "NOISE"
                else "Acoustic Top-3 Calibrated Candidates"
            )
            s4_items.append(_build_top3_chart(aud_chart_title, top3_aud, colors.HexColor("#0F766E")))

        if isinstance(aud_nov, (int, float)) and isinstance(aud_thr, (int, float)) and isinstance(aud_dist, (int, float)) and isinstance(aud_dist_thr, (int, float)):
            s4_items.append(Spacer(1, 5))
            s4_items.append(_build_novelty_threshold_chart("acoustic", float(aud_nov), float(aud_thr), float(aud_dist), float(aud_dist_thr)))

        if isinstance(aud_os, dict) and aud_os.get("reasons"):
            s4_items.append(Spacer(1, 4))
            s4_items.append(Paragraph(f"<b>Acoustic Decision Rationale:</b> {_safe_text(' '.join(aud_os['reasons']))}", body_style))
    else:
        s4_items.append(Paragraph("Acoustic evidence was not supplied.", body_style))
    story.append(KeepTogether(s4_items[:3]))
    for extra in s4_items[3:]:
        story.append(extra)

    # SECTION 5 - MULTIMODAL EVIDENCE ANALYSIS
    disagree = has_cross_modal_disagreement(result_dict)
    s5_items: list[Any] = [Paragraph("SECTION 5 &ndash; MULTIMODAL EVIDENCE ANALYSIS", section_h_style)]
    if isinstance(img_ev, dict) and isinstance(aud_ev, dict):
        if disagree:
            mm_prose = (
                f"Modalities disagreed: visual analysis proposed {img_ev.get('common_name') or 'unknown'} "
                f"({float(img_ev.get('calibrated_confidence') or 0.0) * 100:.1f}%) while acoustic analysis proposed "
                f"{aud_ev.get('common_name') or 'unknown'} ({float(aud_ev.get('calibrated_confidence') or 0.0) * 100:.1f}%). "
                f"Quality-aware fusion retained the case as {outcome['status_label']} ({result_dict.get('evidence_agreement')})."
            )
        elif assess == "NOISE":
            mm_prose = "Both visual and acoustic streams were rejected as non-biological or background noise."
        else:
            mm_prose = (
                f"Visual and acoustic modalities were combined via quality-aware fusion ({result_dict.get('evidence_agreement')}), "
                f"producing final outcome {outcome['status_label']}."
            )
        s5_items.append(Paragraph(_safe_text(mm_prose), body_style))
        if img_ev.get("status") == "OK" and aud_ev.get("status") == "OK":
            s5_items.append(Spacer(1, 4))
            s5_items.append(_build_modal_comparison_chart(img_ev, aud_ev))
    else:
        present = "visual" if isinstance(img_ev, dict) else ("acoustic" if isinstance(aud_ev, dict) else "no")
        missing = "acoustic" if isinstance(img_ev, dict) else ("visual" if isinstance(aud_ev, dict) else "visual or acoustic")
        s5_items.append(
            Paragraph(
                f"Single-modality investigation ({present} evidence only; {missing} evidence was not supplied). "
                f"Fusion decision: {outcome['status_label']} ({_safe_text(result_dict.get('evidence_agreement'))}).",
                body_style,
            )
        )
    story.append(KeepTogether(s5_items))

    # SECTION 6 - ECOLOGICAL PLAUSIBILITY
    eco = result_dict.get("ecological_plausibility")
    eco_prose = format_ecological_summary_prose(eco, assess, result_dict.get("common_name"))
    s6_items: list[Any] = [Paragraph("SECTION 6 &ndash; ECOLOGICAL PLAUSIBILITY", section_h_style)]
    if isinstance(eco, dict):
        geo_val = eco.get("geographic_support", "INSUFFICIENT_EVIDENCE")
        seas_val = (
            "Seasonal evidence unavailable."
            if eco.get("seasonal_support") in {"INSUFFICIENT_EVIDENCE", "INSUFFICIENT_REFERENCE_DATA"}
            else eco.get("seasonal_support", "INSUFFICIENT_EVIDENCE")
        )
        hab_val = (
            "Habitat information not provided."
            if eco.get("habitat_support") in {"NOT_PROVIDED", "UNAVAILABLE"}
            else eco.get("habitat_support", "NOT_PROVIDED")
        )
        elev_val = (
            "Elevation information not provided."
            if eco.get("elevation_compatibility") in {"NOT_PROVIDED", "UNAVAILABLE"}
            else eco.get("elevation_compatibility", "NOT_PROVIDED")
        )
        s6_items.append(Paragraph(_safe_text(eco_prose["headline"]), body_style))
        s6_items.append(Spacer(1, 4))
        s6_items.append(
            KVTable(
                [
                    ("Geographic Support", geo_val, "Seasonal Support", seas_val),
                    ("Habitat Compatibility", hab_val, "Elevation Compatibility", elev_val),
                    ("Reference Records", f"{eco.get('reference_sample_size', 0)} cleaned GBIF records", "Candidate Context", eco.get("species_code") or "N/A"),
                ]
            )
        )
        lims = eco.get("limitations") or []
        if lims:
            s6_items.append(Spacer(1, 3))
            s6_items.append(Paragraph(f"<b>Reference Limitations:</b> {_safe_text(' '.join(lims[:3]))}", body_style))
    else:
        s6_items.append(Paragraph(_safe_text(f"{eco_prose['headline']} {eco_prose['detail']}"), body_style))
    story.append(KeepTogether(s6_items))

    # SECTION 7 - UNCERTAINTY AND LIMITATIONS
    s7_items: list[Any] = [Paragraph("SECTION 7 &ndash; UNCERTAINTY AND LIMITATIONS", section_h_style)]
    unc_notes = [
        f"Prediction entropy: {ent:.3f}; top-1 vs top-2 margin: {margin_text}.",
        "Closed-set classifiers cover only the 10 known Western Ghats and Nilgiris baseline bird species.",
        "Open-set unfamiliarity signals indicate divergence from known prototypes and do not confirm undescribed taxa.",
    ]
    if result_dict.get("warnings"):
        unc_notes.extend([str(w) for w in result_dict["warnings"]])
    if user_notes:
        unc_notes.append(f"Observer field notes: {user_notes}")
    for note in unc_notes:
        s7_items.append(Paragraph(f"&bull; {_safe_text(note)}", body_style))
    story.append(KeepTogether(s7_items[:4]))
    for extra in s7_items[4:]:
        story.append(extra)

    # SECTION 8 - RECOMMENDED FIELD ACTION
    action_text = format_recommendation(result_dict.get("recommended_next_action"))
    action_box = Table(
        [[Paragraph(f"<b>Recommended Action:</b> {_safe_text(action_text)}", body_style)]],
        colWidths=[CONTENT_WIDTH],
    )
    action_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), FOREST_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.9, FOREST_GREEN),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(KeepTogether([Paragraph("SECTION 8 &ndash; RECOMMENDED FIELD ACTION", section_h_style), action_box]))

    # SECTION 9 - MODEL AND DECISION PROVENANCE
    prov = result_dict.get("model_and_threshold_provenance") or {}
    runtime_name = prov.get("inference_runtime") or ("onnxruntime" if str(prov.get("image_checkpoint", "")).endswith(".onnx") else "pytorch")
    img_arch = "EfficientNet-B0 (ONNX CPU)" if runtime_name == "onnxruntime" else "EfficientNet-B0"
    aud_arch = "EfficientNet-B0 MIL topk_mean (ONNX CPU)" if runtime_name == "onnxruntime" else "EfficientNet-B0 MIL (topk_mean)"
    model_rev = prov.get("model_revision") or Path(str(prov.get("image_checkpoint", "v1"))).name
    raw_expl_source = str(result_dict.get("explanation_source", "deterministic_evidence_engine_v2"))
    expl_label = format_explanation_source(raw_expl_source)
    is_live_adaption = raw_expl_source in {"adaption_ai_gemma_lora", "adaption_ai_inference"}
    adaption_status = (
        "Connected (Verified)"
        if is_live_adaption
        else ("Deterministic Fallback Active" if "fallback" in raw_expl_source else "Disconnected (Deterministic Active)")
    )
    prov_tbl = KVTable(
        [
            ("Image Model Architecture", img_arch, "Audio Model Architecture", aud_arch),
            ("Inference Runtime", f"{runtime_name} ({prov.get('device', 'cpu')})", "Calibration Temps (Img / Aud)", f"{prov.get('image_temperature', 'N/A')} / {prov.get('audio_temperature', 'N/A')}"),
            ("Decision Threshold Version", "Validation-Calibrated v1 (Held-out Blocked)", "Explanation Source", expl_label),
            ("Model Artifact Revision", model_rev, "Adaption AI Inference", adaption_status),
        ]
    )
    story.append(KeepTogether([Paragraph("SECTION 9 &ndash; MODEL AND DECISION PROVENANCE", section_h_style), prov_tbl]))

    # SECTION 10 - SCIENTIFIC INTEGRITY NOTICE
    notice_tbl = Table(
        [
            [
                Paragraph(
                    "<b>SCIENTIFIC INTEGRITY NOTICE:</b> Automated assessments support field investigation. "
                    "Potentially unfamiliar observations require independent expert verification before any "
                    "taxonomic or species discovery claim.",
                    disclaimer_style,
                )
            ]
        ],
        colWidths=[CONTENT_WIDTH],
    )
    notice_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF5F5")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#FCA5A5")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(KeepTogether([Paragraph("SECTION 10 &ndash; SCIENTIFIC INTEGRITY NOTICE", section_h_style), notice_tbl]))

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(
            *args,
            observation_id=obs_id,
            generated_iso=generated_iso,
            **kwargs,
        ),
    )
    return buf.getvalue()
