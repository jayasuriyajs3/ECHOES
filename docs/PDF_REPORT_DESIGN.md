# Investigation PDF Report Design (Phase 13E)

**Implementation:** [reporting.py](file:///d:/ooty%20hacks/backend/app/services/reporting.py)  
**Library:** ReportLab (lightweight vector generation, compatible with Render Free 512 MB RAM)

---

## 1. Visual & Layout Corrections Applied

During visual inspection of production PDFs before Phase 13E:
- Long internal action enums (`CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION`) and concatenated fields overflowed table columns.
- Unknown or unfamiliar records displayed raw species names alongside `POTENTIALLY_UNFAMILIAR`.
- Underscore identifiers did not wrap inside narrow table cells.

### Redesigned Dossier Layout
- **Page Geometry:** A4 portrait (`210 × 297 mm`), clean white background, `18 mm` top/bottom margins, `16 mm` left/right margins (`CONTENT_WIDTH = A4_W - 32 mm`).
- **Typography & Wrapping:** Built-in Helvetica / Helvetica-Bold / Helvetica-Oblique (zero external font dependencies) with ReportLab `Paragraph(..., splitLongWords=1)`, underscore zero-width break insertion for long technical IDs, and HTML entity escaping before `<i>` italic binomial formatting.
- **Pagination Safety:** `_NumberedCanvas` two-pass PDF page counter (`Page X of Y` + observation ID footer on every page), `KeepTogether(...)` on section headers + summary blocks, and `repeatRows=1` on candidate tables so multi-page reports never sever headings or clip text.
- **Header Banner:** Forest green header bar (`ECHOES — Multimodal Biodiversity Investigation Report`, `Ooty Hacks 2026 · Mission 02: Beyond the Canopy`) with observation metadata table (ID, timestamps, location, assessment category, investigation priority).

---

## 2. Ten-Section Scientific Structure

1. **SECTION 1 – INVESTIGATION OUTCOME:** Assessment-aware heading, status subtitle, closest reference / leading candidate callout (when unfamiliar or conflicting), scientific caution banner, and summary prose.
2. **SECTION 2 – EVIDENCE SUMMARY:** Calibrated identification/reference confidence, prediction margin (`Not applicable` when cross-modal disagreement or noise), entropy, evidence agreement, signal quality, and decision status.
3. **SECTION 3 – VISUAL EVIDENCE:** Filename, pixel dimensions, mean brightness, Laplacian blur score, quality severity, top-3 candidate table (`repeatRows=1`), lightweight native ReportLab `Drawing` bar chart (`Rejected Visual Model Candidates (Technical Reference Only)` for `NOISE` assessments), numeric novelty & prototype cosine threshold bar chart, and open-set rationale — or explicit `"Photographic evidence was not supplied."`.
4. **SECTION 4 – ACOUSTIC EVIDENCE:** Filename, duration, usable segments, segment consistency (`"One usable segment. Cross-segment consistency cannot be established."` when usable segments `<= 1`), spectral centroid, silence percentage, top-3 candidate table, native confidence bar chart, and numeric novelty gauge — or explicit `"Acoustic evidence was not supplied."`.
5. **SECTION 5 – MULTIMODAL EVIDENCE ANALYSIS:** Comparison chart (`_build_modal_comparison_chart`) when both modalities ran, modality agreement/conflict prose, and fusion notes.
6. **SECTION 6 – ECOLOGICAL PLAUSIBILITY:** Geographic support, seasonal support (`Seasonal evidence unavailable.` when missing), habitat & elevation status (`not provided`), cleaned GBIF reference count, candidate/unfamiliar caveats, and withheld primary display when `NOISE`.
7. **SECTION 7 – UNCERTAINTY AND LIMITATIONS:** Consolidated list of missing modalities, quality issues, single-segment limitations, conflicting signals, and closed-set reference boundaries.
8. **SECTION 8 – RECOMMENDED FIELD ACTION:** Highlighted box containing human-readable recommendation text mapped from the canonical action enum.
9. **SECTION 9 – MODEL AND DECISION PROVENANCE:** Image/audio model architectures, inference runtime (`onnxruntime`), calibration temperatures (`T_image`, `T_audio`), threshold version, explanation provider, and pinned HF model revision (excluding raw host filesystem paths).
10. **SECTION 10 – SCIENTIFIC INTEGRITY NOTICE:** Standardized biodiversity verification disclaimer ensuring automated outputs are never misrepresented as taxonomic discovery proof.

---

## 3. Visual Validation Fixture Coverage

All 10 required dossier scenarios (`KNOWN` image-only, `KNOWN` audio-only single segment, `KNOWN` multimodal agreement, `AMBIGUOUS` disagreement, `POTENTIALLY_UNFAMILIAR` novelty > 1, `NOISE`, `INSUFFICIENT_EVIDENCE`, missing ecology, long binomial taxonomic names, and long recommendations) are validated in [test_phase13e_pdf_reports.py](file:///d:/ooty%20hacks/tests/test_phase13e_pdf_reports.py) and visually inspected as rendered PNG pages via `pypdfium2` under `reports/pdf_validation/` (gitignored).
