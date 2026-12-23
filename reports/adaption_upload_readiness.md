# ECHOES — Adaption AI Upload Readiness Checklist

**Current Operational Status:** Ready for Phase 5 Review & Upload (**0 bytes uploaded, 0 credits consumed in Phase 4D**)

## Verified Pre-Upload Gates
- [x] **Dataset Size Gate (>= 1,000 rows for AutoScientist):** 2051 verified non-duplicate instruction rows prepared (`adaption_train=1709`, `adaption_eval_holdout=342`).
- [x] **Schema Compliance:** Strictly `{prompt, context, completion}` columns matching Adaption Adaptive Data specification.
- [x] **Valid Structured JSON Completions:** 100% parseable JSON completions with conservative scientific fields (`assessment`, `candidate_species`, `evidence_summary`, `uncertainty_reason`, `recommended_action`, `investigation_priority`).
- [x] **Zero Test / Validation / Unfamiliar Leakage:** Frozen test sets, Phase 4A/4B validation sets, 4 held-out unfamiliar species (`ashpri1`, `grejun2`, `mawthr1`, `whcbar1`), quarantined secondary-label recordings, soundscapes, and camera-traps are completely excluded.
- [x] **Zero Direct Privacy / ID / Label Leakage:** No `observation_id`, file paths, ground-truth labels, exact GPS coordinates, or OOF fold IDs appear in external export files (`echoes_real_instructions.jsonl`/`.csv`); provenance lives strictly offline in `datasets/adaption/audit/instruction_provenance.csv`.
- [x] **Honest Rule-Generated Supervision:** Completions are derived from deterministic evidence rules over OOF observables; `datasets.adapt` will be used in Phase 5 (`estimate=True` check first) to audit and refine reasoning consistency without fabricating field measurements.
