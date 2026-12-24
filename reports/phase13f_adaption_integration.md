# Phase 13F — Adaption AI Provider Integration & Production Readiness

**Generated:** `2026-12-24T16:41:30.322072+00:00`  
**Default Production Provider:** `deterministic` (`ECHOES_EXPLANATION_PROVIDER=deterministic`)  
**Hosted Adaption Stack Availability:** `False` (`0` active inference stacks verified via read-only `adaption` SDK; paid stack creation avoided per constraints)

---

## 1. Architecture & Safeguards
- **Pluggable Providers (`backend/app/providers/explanation.py`):** Supports `deterministic`, `adaption_local`, and `adaption_ai` through `BackendSettings`.
- **Non-Override Guardrails (`src/echoes/adaption/guardrails.py`):** Zero-dependency pure Python guardrail engine guarantees LLMs never override CNN `assessment`, `candidate_species`, `calibrated_confidence`, open-set novelty thresholds, ecological checks, or `investigation_priority`. Any guardrail failure falls back automatically to `DeterministicEvidenceExplainer` and tags provenance as `Deterministic Fallback`.
- **Privacy & Minimum Payload:** `build_sanitized_evidence_context` sends only structured triage probabilities, quality flags, and ecological status strings — never raw images, audio files, filenames, session IDs, or exact GPS coordinates.

## 2. Production Render Free Compatibility (512 MB RAM)
- Neither `transformers`, `peft`, `bitsandbytes`, `torch`, nor Gemma weights are installed or loaded in `deployment/render/`.
- Render Free stays safely under 512 MB RAM running ONNX Runtime CPU + `deterministic_evidence_engine_v2`.

## 3. API & Frontend Dashboard Integration
- `GET /api/adaption/metrics` and `GET /api/adaption/evaluation` expose verified sanitized curation, training loss history, offline evaluation results, and separated live connectivity flags without secrets.
- The Model Intelligence page renders Training Overview, Dataset Transformation Pipeline, Model Performance Comparison, Loss Curve, Explanation Comparison, and Runtime Status badges.
