# Phase 14F Future Integration Contract — Ghost Population API & Render Feasibility

**Module Boundary:** Completely decoupled under `ghost_population/inference/service.py` (`GhostPopulationService`). Neither `backend/` nor `frontend/` has been modified yet.

---

## 1. Proposed Read-Only API Endpoints (Future Phase 14F)
All endpoints should return ECHOES's standard `ApiResponse[T]` envelope without exposing raw `BLIND` internal file paths or unpermitted datasets:

1. `GET /api/ghost/summary`
   - Backed directly by sanitized precomputed `reports/ghost_population/dashboard_summary.json` (`<15 KB`).
   - Returns dataset totals (`120` sites, `60 CAL`, `60 BLIND`, `10` species), calibrated vs naive `W0..W3` trends across `CENTRAL`, `NORTH`, `SOUTH`, `M3` vs `M1` improvements, and selected audit summary (`20` sites, `30/30` cost).
2. `GET /api/ghost/models`
   - Returns `reports/ghost_population/model_comparison.csv` rows + `subgroup_analysis_cal_m3` from `evaluation_summary.json`.
3. `GET /api/ghost/audit-plan`
   - Query params: optional `budget` (`int = 30`), `min_per_region` (`int = 2`).
   - Default returns precomputed `ghost_field_audit_plan.csv`; custom `budget != 30` triggers fast `scipy.optimize.milp` re-solve (`<25 ms`) via `GhostPopulationService.reoptimize_custom_budget()`.
4. `GET /api/ghost/blind-trends`
   - Returns aggregate region × wave corrected occupancy trajectories and conservative uncertainty intervals cleanly labeled `UNEVALUATED_BLIND_PREDICTION`.

---

## 2. Frontend Dashboard Visualizations (Planned Tab: `Ghost Population`)
- **Paradox Dual Chart:** Interactive Region × Wave line chart contrasting *Naive Reported Rate* vs *Corrected Presence Probability* (`95% CI` ribbon).
- **Model Progression & Calibration Card:** Brier / LogLoss / ROC-AUC / Trend MAE table + Calibration curve.
- **MILP Field Audit Allocator:** Interactive budget slider (`15–45` units) calling `reoptimize_custom_budget()` and updating regional site badges (`CENTRAL`, `NORTH`, `SOUTH`) on the regional table/scatter chart.

---

## 3. Render Free (512 MB RAM) Deployment Assessment
- **Existing ONNX Backend Baseline RAM:** `~218–328 MB` RSS.
- **Ghost Precomputed JSON Strategy (`RECOMMENDED FOR PRODUCTION`):** Serving precomputed `dashboard_summary.json`, `model_comparison.csv`, and `ghost_field_audit_plan.csv` + optional lightweight `scipy.optimize.milp` budget re-solve over 60 rows consumes **`< 10 MB` incremental RAM** and **`< 25 ms`** latency—zero risk of exceeding 512 MB alongside ONNX CNN inference.
- **Full Model Retraining / Batch Scoring:** Keep `scripts/ghost_train_advanced.py` offline / CI-only; never load raw 57k detector pickles or fit GBDT inside Render Free web dynos.
