# Scientific Decision Presentation & Evidence Integrity (Phase 13D)

**Platform:** ECHOES — Multimodal Biodiversity Discovery and Investigation Platform  
**Status:** Implemented (Backend + PDF + React UI)

---

## 1. Problems Discovered

During production validation on Vercel + Render Free:

1. **Misleading Result Headings:**
   - `NOISE` assessments displayed the top candidate species (e.g., `White-throated Kingfisher · 41.0%`) as the primary heading instead of identifying the signal as rejected environmental noise.
   - `POTENTIALLY_UNFAMILIAR` detections displayed the closest known class (e.g., `House Crow · 46.9%`) as the primary species headline, obscuring its open-set status.
   - `AMBIGUOUS` cross-modal disagreements displayed one arbitrary candidate as the top headline alongside a placeholder `uncertainty_margin = 0.000`.
2. **Novelty Scale Confusion:** Raw open-set `novelty_score` (weighted combination of calibrated uncertainty, normalized entropy, and scaled cosine distance) is unbounded above `1.0` (e.g. `1.099`) and was displayed awkwardly alongside percentage bars.
3. **Raw Internal Enums:** Triage actions such as `CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION` appeared verbatim in badges, cards, and PDF tables.
4. **Inconsistent Scientific Explanations & Single-Segment Claim:** Deterministic explanations occasionally referenced absent modalities or failed to state that a single non-silent audio segment cannot establish cross-segment consistency.
5. **Misleading Ecological & Dashboard Attribution:** `POTENTIALLY_UNFAMILIAR` ecological summaries lacked an explicit closest-reference disclaimer, and `compute_species_distribution` counted non-`KNOWN` candidates alongside `KNOWN` observations.

---

## 2. Implemented Architecture

Centralized assessment presentation logic lives in two synchronized layers while preserving all underlying CNN weights, frozen thresholds, calibration temperatures, and fusion formulas unchanged:

- **Backend:** [presentation.py](file:///d:/ooty%20hacks/backend/app/services/presentation.py) (`present_investigation_outcome`, `format_recommendation`, `has_cross_modal_disagreement`, `is_margin_applicable`, `format_ecological_summary_prose`, `build_alert_title`)
- **Frontend:** [presentation.ts](file:///d:/ooty%20hacks/frontend/src/lib/presentation.ts) + [InvestigationDetailView.tsx](file:///d:/ooty%20hacks/frontend/src/components/InvestigationDetailView.tsx) + [Badges.tsx](file:///d:/ooty%20hacks/frontend/src/components/Badges.tsx)

### Assessment Heading Rules

| Assessment | Primary Heading | Secondary Subtitle | Special Presentation Controls |
|---|---|---|---|
| `KNOWN` | Candidate Common Name | *Scientific Name* | Standard `Calibrated Identification Confidence` |
| `POTENTIALLY_UNFAMILIAR` | `Potentially Unfamiliar Species` | `Outside the known species reference distribution` | Deep-violet caution banner + separate `Closest Known Reference` & `Closest Reference Confidence` |
| `AMBIGUOUS` (disagreement) | `Conflicting Wildlife Evidence` | Visual vs. acoustic disagreement note | Side-by-side `Visual Candidate` & `Acoustic Candidate` cards + `Top-1 vs Top-2 Margin: Not applicable` |
| `AMBIGUOUS` (single/borderline) | `Identification Requires Review` | Uncertainty note | Separate leading candidate pending verification |
| `NOISE` | `Environmental Noise Detected` | Modality-specific rejection message | Rejected candidates restricted to expandable `Technical Details` |
| `INSUFFICIENT_EVIDENCE` | `Insufficient Evidence` | `Additional or higher-quality evidence required` | Margin & confidence marked `Not applicable` |

---

## 3. Numeric Telemetry & Explanatory Safeguards

- **Novelty & Distance Gauges:** Rendered on their true mathematical scale (`novelty_score`, `prototype_cosine_distance`) with explicit frozen threshold markers (`Below reference threshold` vs `Above reference threshold`) and accessible `InfoTooltip` definitions for non-technical investigators.
- **Structured 6-Section Explanations:** `DeterministicEvidenceExplainer` ([engine.py](file:///d:/ooty%20hacks/src/echoes/investigation/engine.py)) emits only relevant sections (`Investigation Summary`, `Visual Findings`, `Acoustic Findings`, `Ecological Context`, `Sources of Uncertainty`, `Recommended Next Action`), never claims absent modalities were inspected, and renders `"One usable segment. Cross-segment consistency cannot be established."` when `usable_non_silent_segments <= 1`.
- **Recommendation Enums:** All 8 canonical recommendation enums map to natural English in both UI and PDF with graceful fallback phrasing for future enums.
- **Dashboard Integrity:** [repository.py](file:///d:/ooty%20hacks/backend/app/db/repository.py) (`compute_species_distribution`) counts strictly `assessment == "KNOWN"` and `is_independent_evidence == True`, separating unfamiliar reference candidates and triage priorities into dedicated charts.
