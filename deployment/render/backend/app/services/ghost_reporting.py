"""Professional A4 scientific PDF report generator for The Ghost Population bonus challenge."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_X = 16 * mm
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

FOREST_GREEN = colors.HexColor("#1B5E3F")
FOREST_DARK = colors.HexColor("#16241B")
FOREST_LIGHT = colors.HexColor("#E6F2EC")
FOREST_BORDER = colors.HexColor("#B7DBC8")
SLATE_TEXT = colors.HexColor("#334439")
MUTED_TEXT = colors.HexColor("#516256")
CARD_BG = colors.HexColor("#F8FAF6")
GRID_BORDER = colors.HexColor("#CBD5E1")
GOLD_ACCENT = colors.HexColor("#C89B3C")


class _GhostNumberedCanvas(canvas.Canvas):
    def __init__(self, *args: Any, generated_iso: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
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
        if page_num > 1:
            self.setStrokeColor(FOREST_BORDER)
            self.setLineWidth(0.7)
            self.line(MARGIN_X, PAGE_HEIGHT - 12 * mm, PAGE_WIDTH - MARGIN_X, PAGE_HEIGHT - 12 * mm)
            self.setFont("Helvetica", 7.5)
            self.setFillColor(MUTED_TEXT)
            self.drawString(MARGIN_X, PAGE_HEIGHT - 10 * mm, "ECHOES | Team COGNEXA (OTY114) — The Ghost Population Scientific Report")
        self.setStrokeColor(GRID_BORDER)
        self.setLineWidth(0.6)
        self.line(MARGIN_X, 13 * mm, PAGE_WIDTH - MARGIN_X, 13 * mm)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(MUTED_TEXT)
        self.drawString(MARGIN_X, 8.5 * mm, f"ECHOES Bonus Challenge Report | Team COGNEXA (ID: OTY114) | Generated: {self._gen_iso}")
        self.drawRightString(PAGE_WIDTH - MARGIN_X, 8.5 * mm, f"Page {page_num} of {total_pages}")
        self.restoreState()


def build_ghost_pdf_bytes(payload: dict[str, Any]) -> bytes:
    """Render structured multi-page A4 scientific PDF report from precomputed sanitized Ghost payload."""
    buf = BytesIO()
    gen_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title="ECHOES — The Ghost Population Scientific Report",
        author="Team COGNEXA (OTY114)",
    )

    styles = getSampleStyleSheet()
    s_sec = ParagraphStyle(
        "GhostSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=14,
        textColor=FOREST_GREEN,
        spaceBefore=8,
        spaceAfter=4,
    )
    s_body = ParagraphStyle(
        "GhostBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12.5,
        textColor=SLATE_TEXT,
    )
    s_small = ParagraphStyle(
        "GhostSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=11.0,
        textColor=SLATE_TEXT,
    )
    s_hdr_title = ParagraphStyle("GhostHdrT", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=colors.white)
    s_hdr_sub = ParagraphStyle("GhostHdrS", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=13, textColor=FOREST_LIGHT)

    def _p(text: Any, style: ParagraphStyle = s_body) -> Paragraph:
        return Paragraph(escape(str(text)), style)

    def _tbl(rows: list[list[Any]], widths: list[float], repeat_rows: int = 1) -> Table:
        t = Table(rows, colWidths=widths, repeatRows=repeat_rows)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), FOREST_LIGHT),
                    ("TEXTCOLOR", (0, 0), (-1, 0), FOREST_DARK),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                    ("GRID", (0, 0), (-1, -1), 0.45, GRID_BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return t

    story: list[Any] = []
    sm = payload["summary"]

    # Header Banner
    banner = Table(
        [
            [_p("ECHOES — THE GHOST POPULATION", s_hdr_title)],
            [_p("Sampling-Bias Correction, Ecological Occupancy Modelling & Field Verification Optimisation", s_hdr_sub)],
            [_p(f"Ooty Hacks 2026 Bonus Mission  |  Team COGNEXA  |  Team ID: OTY114  |  Generated: {gen_iso}", s_hdr_sub)],
        ],
        colWidths=[CONTENT_WIDTH],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), FOREST_GREEN),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 7))

    # 1. Problem Statement & Overview
    story.append(KeepTogether([
        _p("1. PROBLEM STATEMENT & DATASET OVERVIEW", s_sec),
        _p(
            "Observed wildlife detections across NORTH, CENTRAL, and SOUTH regions exhibited conflicting trends "
            "because sensor operational effort collapsed in NORTH while Firmware F2 doubled baseline false-positive "
            "rates in SOUTH. Using 60 labelled CAL sites (2,400 observations across W0–W3) and 60 unlabelled BLIND "
            "sites (2,400 predictions), we separate true ecological presence from sensor and sampling confounders."
        ),
        Spacer(1, 4),
        _tbl(
            [
                [_p("Metric"), _p("Verified Value"), _p("Metric"), _p("Verified Value")],
                [_p("Survey Sites"), _p(f"{sm['total_sites']} (60 CAL / 60 BLIND)"), _p("Calibrated Model"), _p(sm["selected_model"])],
                [_p("Species / Waves"), _p(f"{sm['species_monitored']} species / {sm['survey_waves']} waves"), _p("CAL 5-Fold CV Accuracy"), _p(f"{sm['cal_cv_accuracy']*100:.2f}% (ROC-AUC {sm['roc_auc']:.5f})")],
                [_p("Cleaned Detector Rows"), _p(f"{sm['clean_detector_records']:,} ({sm['clean_surveys']:,} surveys)"), _p("Brier / Log Loss"), _p(f"{sm['brier_score']:.5f} / {sm['log_loss']:.5f}")],
                [_p("Blind Predictions"), _p(f"{sm['blind_predictions_count']:,} (Unevaluated)"), _p("Field Audit Budget"), _p(f"{sm['budget_used']}/{sm['budget_total']} units across {sm['verification_sites_selected']} sites")],
            ],
            [CONTENT_WIDTH * 0.22, CONTENT_WIDTH * 0.28, CONTENT_WIDTH * 0.22, CONTENT_WIDTH * 0.28],
        ),
    ]))
    story.append(Spacer(1, 6))

    # 2. Methodology & Data Cleaning
    story.append(_p("2. DATA CLEANING & SCIENTIFIC METHODOLOGY", s_sec))
    dq = payload["data_quality"]
    story.append(_p(
        f"Resolved {dq['total_duplicates_resolved']} duplicate rows across habitat, survey, and detector tables; "
        f"normalized string casing/whitespace reducing unmatched join IDs from {dq['raw_join_mismatch_before_norm']} to "
        f"{dq['raw_join_mismatch_after_norm']}; converted {dq['percentage_string_scores_fixed']} percentage score strings "
        f"and {dq['boolean_string_detections_fixed']} text booleans; treated {dq['structural_outage_surveys']} zero-active "
        "outage surveys (4,430 detector records) neutrally (LLR = 0) instead of imputing artificial zeros."
    ))
    story.append(Spacer(1, 4))
    meth_rows = [[_p("Pipeline Stage"), _p("Scientific Design & Safeguards")]]
    for st in payload["methodology_steps"]:
        meth_rows.append([_p(st["title"], s_small), _p(st["summary"], s_small)])
    story.append(_tbl(meth_rows, [CONTENT_WIDTH * 0.30, CONTENT_WIDTH * 0.70]))
    story.append(Spacer(1, 6))

    # 3. Validation Results
    story.append(_p("3. MODEL COMPARISON (5-FOLD SITE-GROUPED CAL CROSS-VALIDATION)", s_sec))
    m_rows = [[_p("Model"), _p("Acc@0.5"), _p("ROC-AUC"), _p("Brier"), _p("Log Loss"), _p("Trend MAE"), _p("Loss F1")]]
    for m in payload["model_comparison"]["models"]:
        m_rows.append([
            _p(m["model_name"], s_small),
            _p(f"{m['accuracy_at_05']*100:.2f}%", s_small),
            _p(f"{m['roc_auc']:.5f}", s_small),
            _p(f"{m['brier_score']:.5f}", s_small),
            _p(f"{m['log_loss']:.5f}", s_small),
            _p(f"{m['region_wave_trend_mae']:.5f}", s_small),
            _p(f"{m.get('local_loss_roc_auc', 0):.4f}", s_small),
        ])
    story.append(_tbl(m_rows, [CONTENT_WIDTH * 0.34, CONTENT_WIDTH * 0.11, CONTENT_WIDTH * 0.11, CONTENT_WIDTH * 0.11, CONTENT_WIDTH * 0.11, CONTENT_WIDTH * 0.11, CONTENT_WIDTH * 0.11]))
    story.append(Spacer(1, 4))
    story.append(_p(payload["model_comparison"]["metric_caveat"], s_small))
    story.append(Spacer(1, 6))

    # 4. Regional Findings
    story.append(_p("4. RECONCILED REGIONAL FINDINGS (DETECTION VS. ESTIMATED OCCUPANCY)", s_sec))
    for ins in payload["insights"]:
        story.append(KeepTogether([
            _p(f"{ins['region']} — {ins['pattern_type']}: {ins['headline']}", s_body),
            _p(f"Evidence: {ins['evidence']}", s_small),
            _p(f"Recommended Action: {ins['recommended_action']}", s_small),
            Spacer(1, 3),
        ]))

    # 5. Field Verification MILP Allocation
    ap = payload["audit_plan"]
    story.append(KeepTogether([
        _p("5. FIELD VERIFICATION RESOURCE ALLOCATION (EXACT 0-1 MILP)", s_sec),
        _p(
            f"Budget Utilised: {ap['budget_used']}/{ap['budget_total']} units across {ap['selected_sites_count']} BLIND sites "
            f"(CENTRAL: {ap['region_counts']['CENTRAL']} sites / {ap['region_costs']['CENTRAL']} units, "
            f"NORTH: {ap['region_counts']['NORTH']} sites / {ap['region_costs']['NORTH']} units, "
            f"SOUTH: {ap['region_counts']['SOUTH']} sites / {ap['region_costs']['SOUTH']} units; "
            f"Total Utility: {ap['total_utility']:.4f})."
        ),
    ]))
    story.append(Spacer(1, 4))
    audit_rows = [[_p("Site ID"), _p("Region"), _p("Cost"), _p("Utility"), _p("Exp. Losses"), _p("Mean Entropy")]]
    for srow in ap["selected_sites"]:
        audit_rows.append([
            _p(srow["site_id"], s_small),
            _p(srow["region"], s_small),
            _p(srow["audit_cost"], s_small),
            _p(f"{srow['utility_score']:.4f}", s_small),
            _p(f"{srow['expected_local_losses']:.2f}", s_small),
            _p(f"{srow['mean_entropy']:.4f}", s_small),
        ])
    story.append(_tbl(audit_rows, [CONTENT_WIDTH * 0.18, CONTENT_WIDTH * 0.16, CONTENT_WIDTH * 0.12, CONTENT_WIDTH * 0.18, CONTENT_WIDTH * 0.18, CONTENT_WIDTH * 0.18]))
    story.append(Spacer(1, 6))

    # 6. Limitations & Conservation Notice
    story.append(KeepTogether([
        _p("6. LIMITATIONS & CONSERVATION INTEGRITY NOTICE", s_sec),
        _p(
            "Blind site evaluations have zero hidden ground truth locally and remain explicitly unlabelled against true outcomes. "
            "Model transfer assumes comparable F1/F2 sensor characteristics between CAL and BLIND partitions. "
            "High priority sites identified here warrant direct biological verification rather than automated policy action alone.",
            s_small,
        ),
    ]))

    doc.build(story, canvasmaker=lambda *a, **kw: _GhostNumberedCanvas(*a, generated_iso=gen_iso, **kw))
    return buf.getvalue()
