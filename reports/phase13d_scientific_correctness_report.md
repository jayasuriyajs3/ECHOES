# Phase 13D Completion Report — Scientific Correctness, Evidence Integrity & UX

**Date:** 2026-12-24  
**Scope:** Scientific result presentation, numeric novelty/distance visualization, structured explanations, human-readable recommendations, SHA-256 + pHash duplicate evidence protection, dashboard integrity, ecological disclaimers, and UI refinement.

---

## 1. Problems Discovered & Root Causes

1. **Misleading Result Headings (`NOISE`, `POTENTIALLY_UNFAMILIAR`, `AMBIGUOUS`):** UI tables, investigation hero banners, alerts, and PDF titles displayed `common_name` directly even when the biological assessment rejected the signal as environmental noise, flagged it as outside the known species distribution, or reported conflicting visual vs. acoustic species.
2. **Inapplicable Margin & Novelty Scale Distortion:** Cross-modal disagreements passed `uncertainty_margin = 0.0` placeholders and rendered `novelty_score` (`0.0–1.35+`) next to percentage progress bars without mathematical thresholds or scale explanations.
3. **Raw Action Enums:** Triage enums (e.g., `CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION`) surfaced verbatim in UI cards and PDFs.
4. **Explanatory Wording Flaws:** Deterministic narratives occasionally stated visual/acoustic checks together for unimodal inputs or implied cross-segment consistency on a single usable audio window.
5. **Duplicate Observation & Cluster Inflation:** Submitting identical image/audio bytes twice in one session created duplicate database rows, distorted alerts, and falsely formed recurring unfamiliar cosine clusters (`mean_cosine_similarity = 1.0000`).
6. **Dashboard Species Inflation:** `compute_species_distribution` counted candidate names from `AMBIGUOUS`, `POTENTIALLY_UNFAMILIAR`, and `NOISE` rows alongside `KNOWN` species.

---

## 2. Implemented Solutions

### Centralized Presentation & Enums
- Added [presentation.py](file:///d:/ooty%20hacks/backend/app/services/presentation.py) and [presentation.ts](file:///d:/ooty%20hacks/frontend/src/lib/presentation.ts).
- All 5 assessment categories resolve to assessment-aware primary headings, subtitles, status badges (emerald `KNOWN`, deep violet `POTENTIALLY_UNFAMILIAR`, amber `AMBIGUOUS`, slate `NOISE`, muted blue-grey `INSUFFICIENT_EVIDENCE`), explicit caution banners, and `"Not applicable"` margins whenever modalities disagree or signal is rejected.
- Translated all 8 recommendation enums (`RECOMMENDATION_LABELS`) into officer-friendly prose with graceful fallback phrasing.
- Added accessible `InfoTooltip` definitions ([Badges.tsx](file:///d:/ooty%20hacks/frontend/src/components/Badges.tsx)) and numeric novelty/cosine threshold gauges ([InvestigationDetailView.tsx](file:///d:/ooty%20hacks/frontend/src/components/InvestigationDetailView.tsx)) alongside collapsible `Technical Details`.

### Scientific Explanations & Ecological Phrasing
- Updated `DeterministicEvidenceExplainer` in [engine.py](file:///d:/ooty%20hacks/src/echoes/investigation/engine.py) to emit 6 clean sections (`Investigation Summary`, `Visual Findings`, `Acoustic Findings`, `Ecological Context`, `Sources of Uncertainty`, `Recommended Next Action`), strictly scoped to present modalities, emitting `"One usable segment. Cross-segment consistency cannot be established."` when `usable_non_silent_segments <= 1`.
- Applied assessment-aware GBIF ecological disclaimers across UI and PDFs (withholding rejected `NOISE` ecology from primary view, marking missing season/elevation/habitat transparently, and warning that `POTENTIALLY_UNFAMILIAR` ecological context refers only to the closest known reference).

### Duplicate Detection & Non-Destructive Schema Migration
- Updated [validation.py](file:///d:/ooty%20hacks/backend/app/services/validation.py) with SHA-256 byte hashing, canonical `evidence_fingerprint` formatting, and `ImageHash` perceptual hashing.
- Extended `ObservationRecord` ([models.py](file:///d:/ooty%20hacks/backend/app/db/models.py)) with 8 backward-compatible columns and partial unique index `ix_obs_session_unique_fingerprint`, applied non-destructively via `_apply_non_destructive_migrations()` in [database.py](file:///d:/ooty%20hacks/backend/app/db/database.py). Historical rows remain safely labeled `duplication_status = "unverified"`.
- Updated [inference.py](file:///d:/ooty%20hacks/backend/app/routers/inference.py) & [repository.py](file:///d:/ooty%20hacks/backend/app/db/repository.py) for session-scoped pre-inference deduplication, `IntegrityError` concurrency protection, partial multimodal media reuse tracking, near-duplicate warnings, and duplicate exclusion from clusters/alerts.

### Dashboard Scientific Integrity
- Updated `compute_species_distribution`, `compute_unfamiliar_reference_distribution`, `compute_priority_distribution`, and `compute_dashboard_summary` in [repository.py](file:///d:/ooty%20hacks/backend/app/db/repository.py), [dashboard.py](file:///d:/ooty%20hacks/backend/app/routers/dashboard.py), [AnalyticsCharts.tsx](file:///d:/ooty%20hacks/frontend/src/components/AnalyticsCharts.tsx), and [DashboardPage.tsx](file:///d:/ooty%20hacks/frontend/src/pages/DashboardPage.tsx) to strictly isolate confirmed `KNOWN` species distribution from unfamiliar references, duplicates, ambiguous candidates, and noise.

---

## 3. Verification Summary

- **Automated Backend Suite (`python -m pytest -q`):** `98 passed, 3 warnings in 68.81s` against isolated temporary SQLite databases (live Neon PostgreSQL untouched).
- **Frontend Lint & Build:** `eslint .` exit code `0`; `tsc -b && vite build` exit code `0`.
- **Live Browser E2E (`frontend/tests/e2e.spec.ts`):** `2 passed` (`19.5s`) against local ONNX CPU backend (`127.0.0.1:7860`) and Vite preview (`127.0.0.1:5173`), covering real `KNOWN` multimodal agreement, `POTENTIALLY_UNFAMILIAR` caution & novelty gauge, duplicate rejection & zero cluster inflation, real recurring unfamiliar cluster (`cosine = 0.8077`), real `NOISE` audio, real multimodal disagreement (`Black Drongo` photo vs `Asian Koel` audio), history, dashboard counts, session isolation, responsive viewports (`375px`, `768px`, `1366px`, `1920px`), and fixture-simulated cold-start recovery preserving uploaded files.

---

## 4. Remaining Limitations & Rollback

- Existing models remain strictly closed-set across 10 known bird classes; `POTENTIALLY_UNFAMILIAR` always requires expert confirmation.
- `adaption_ai_connected` remains `false` (`deterministic_evidence_engine_v2` active), ready for Phase 13F evaluation.
- Rollback requires only redeploying the prior Render/Vercel build; added SQL columns are nullable/defaulted and backward-compatible.
