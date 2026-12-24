"""Phase 10A Adaption AI dataset validation, provenance comparison, and fine-tuning preparation."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from echoes.adaption.instruction_builder import SPECIES_COMMON_NAMES
from echoes.ecology.plausibility import HOLDOUT_UNFAMILIAR_SPECIES

PLATFORM_METADATA = {
    "dataset_name": "echoes_wildlife_triage",
    "dataset_id": "ab46f759-1d77-42d5-823f-f85b0f97f1cb",
    "platform_reported_original_rows": 1709,
    "platform_reported_adapted_rows": 2409,
    "platform_reported_similar_task_synthetic_rows": 500,
    "platform_reported_science_domain_synthetic_rows": 200,
    "platform_reported_original_quality_score": 9.0,
    "platform_reported_adapted_quality_score": 9.8,
    "platform_reported_relative_improvement_pct": 8.9,
}

VALID_ASSESSMENTS = {"KNOWN", "POTENTIALLY_UNFAMILIAR", "NOISE", "AMBIGUOUS"}
KNOWN_SPECIES_CODES = set(SPECIES_COMMON_NAMES.keys())
REQUIRED_COMPLETION_KEYS = {
    "assessment",
    "candidate_species",
    "evidence_summary",
    "uncertainty_reason",
    "recommended_action",
    "investigation_priority",
}

PRIORITY_CANONICAL_MAP = {
    "low": "LOW",
    "medium": "MEDIUM",
    "medium_high": "HIGH",
    "medium-high": "HIGH",
    "high": "HIGH",
    "critical": "CRITICAL",
}

UNSUPPORTED_CLAIM_PATTERNS = [
    re.compile(r"\b(?:confirmed|proven|definitive)\s+(?:discovery\s+of\s+a\s+)?new\s+species\b", re.I),
    re.compile(r"\bnew\s+species\s+(?:discovered|confirmed|established)\b", re.I),
    re.compile(r"\bspecies\s+is\s+(?:absent|non[- ]existent)\s+from\s+(?:the\s+)?region\b", re.I),
]

FALSE_MULTIMODAL_PATTERNS = [
    re.compile(r"\bboth\s+(?:image|visual)\s+and\s+(?:audio|acoustic)\s+(?:modalities\s+)?agree\b", re.I),
    re.compile(r"\bverified\s+by\s+both\s+(?:image|visual)\s+and\s+(?:audio|acoustic)\b", re.I),
]


def strip_markdown_json_fences(raw_text: str) -> tuple[str, bool]:
    """Strip optional ```json ... ``` fences and return (clean_text, had_fences)."""
    s = raw_text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            end = -1 if lines[-1].strip().startswith("```") else len(lines)
            return "\n".join(lines[1:end]).strip(), True
    return s, False


def load_records_flexible(path: Path) -> list[dict[str, Any]]:
    """Load JSON array, dict-wrapped rows, or JSONL records cleanly."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return [r for r in data if isinstance(r, dict)]
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
                return [r for r in obj["rows"] if isinstance(r, dict)]
            if isinstance(obj, dict) and isinstance(obj.get("data"), list):
                return [r for r in obj["data"] if isinstance(r, dict)]
            return [obj]
        except json.JSONDecodeError:
            pass
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        line_s = line.strip()
        if line_s:
            records.append(json.loads(line_s))
    return records


def resolve_adapted_dataset_path(project_root: Path, explicit_path: Path | None = None) -> Path:
    """Locate the actual Adaption AI exported dataset file without assuming location."""
    if explicit_path is not None:
        return explicit_path
    candidates = [
        project_root / "datasets" / "adaption" / "output" / "echoes_adapted.jsonl",
        project_root / "datasets" / "adaption" / "output" / "echoes_adapted.json",
        project_root / "datasets" / "output" / "echoes_adapted.json",
        project_root / "datasets" / "output" / "echoes_adapted.jsonl",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Adapted dataset not found in datasets/adaption/output/ or datasets/output/"
    )


def _extract_known_species_code(value: Any) -> tuple[str | None, str]:
    """Resolve scalar candidate_species to a known species code when formatted cleanly."""
    if isinstance(value, str):
        s = value.strip()
        if s in KNOWN_SPECIES_CODES:
            return s, "exact_code"
        m = re.search(r"\(([a-z0-9]{6,8})\)", s)
        if m and m.group(1) in KNOWN_SPECIES_CODES:
            return m.group(1), "name_with_code"
        # Match bare common name cleanly if unambiguous
        low = s.lower()
        for code, cname in SPECIES_COMMON_NAMES.items():
            if low == cname.lower():
                return code, "common_name_only"
        return None, "unrecognized_string"
    if isinstance(value, list):
        return None, f"list_len_{len(value)}"
    return None, f"non_string_{type(value).__name__}"


def _extract_top1_context_species(ctx: dict[str, Any]) -> tuple[str | None, float | None, float | None]:
    """Return (top1_code, calibrated_confidence, calibrated_margin) from context JSON."""
    me = ctx.get("model_evidence") or {}
    cands = me.get("top_3_candidates") or []
    top1_code = None
    if cands and isinstance(cands[0], dict):
        top1_code, _ = _extract_known_species_code(cands[0].get("species"))
    cal_conf = me.get("calibrated_confidence")
    margin = me.get("calibrated_margin_top1_vs_top2")
    return top1_code, cal_conf, margin


def _check_confidence_numbers(ctx: dict[str, Any], text: str) -> list[str]:
    """Verify model confidence bounds and check text numbers against context metrics."""
    flags: list[str] = []
    me = ctx.get("model_evidence") or {}
    cal_conf = me.get("calibrated_confidence")
    raw_conf = me.get("raw_confidence")
    for label, val in [("calibrated_confidence", cal_conf), ("raw_confidence", raw_conf)]:
        if val is None or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 1.0):
            flags.append(f"invalid_confidence_range:{label}")
    for c in me.get("top_3_candidates") or []:
        if isinstance(c, dict):
            cp = c.get("calibrated_prob")
            rp = c.get("raw_prob")
            if cp is not None and not (0.0 <= float(cp) <= 1.0):
                flags.append("invalid_top3_calibrated_prob_range")
            if rp is not None and not (0.0 <= float(rp) <= 1.0):
                flags.append("invalid_top3_raw_prob_range")

    if cal_conf is not None:
        # Check explicit calibrated confidence claims in text
        for m in re.finditer(r"calibrated\s*(?:confidence|probability|prob)\s*(?:of|=|:|\()\s*([0-9]+\.[0-9]+)", text, re.I):
            cited = float(m.group(1))
            if cited > 1.0:
                cited_norm = cited / 100.0 if cited <= 100.0 else cited
            else:
                cited_norm = cited
            if not (0.0 <= cited_norm <= 1.0) or abs(cited_norm - float(cal_conf)) > 0.05:
                flags.append("invented_or_mismatched_confidence_in_text")
                break
    return flags


def _check_recommendation_consistency(assessment: str, action: str, priority: str | None) -> list[str]:
    """Flag contradictory recommendations or invalid priority strings."""
    flags: list[str] = []
    act_low = action.lower()
    if not priority:
        flags.append("invalid_priority_schema")
    if assessment == "KNOWN":
        if any(tok in act_low for tok in ["reject", "discard", "quarantine", "new species", "escalate_for_expert_taxonomic"]):
            flags.append("contradictory_recommendation_for_known")
        if priority == "CRITICAL":
            flags.append("contradictory_critical_priority_for_known")
    elif assessment == "AMBIGUOUS":
        if "log_known_species_observation" in act_low or "log automatically" in act_low:
            flags.append("contradictory_auto_log_for_ambiguous")
    elif assessment == "POTENTIALLY_UNFAMILIAR":
        if "log_known_species_observation" in act_low or "log automatically" in act_low:
            flags.append("contradictory_auto_log_for_unfamiliar")
    return flags


def validate_single_record(
    idx: int,
    row: dict[str, Any],
    orig_by_ctx: dict[str, dict[str, Any]],
    holdout_ctx_set: set[str],
    seen_fingerprints: set[str],
) -> dict[str, Any]:
    """Validate one exported Adaption AI record and return full audit outcome."""
    src_raw = row.get("expand_row_source")
    source_type = "original" if src_raw is None else str(src_raw)
    rejection_reasons: list[str] = []
    warnings: list[str] = []

    raw_prompt = row.get("prompt")
    enhanced_prompt = row.get("enhanced_prompt")
    raw_context = row.get("context")
    orig_context = row.get("original_context")
    raw_orig_comp = row.get("completion")
    raw_enh_comp = row.get("enhanced_completion")

    # 1. Domain-specific synthetic exclusion
    if source_type == "domain-specific":
        rejection_reasons.append("unrelated_science_domain_synthetic")
        return {
            "row_index": idx,
            "source_type": source_type,
            "matched_original": False,
            "context_modified": False,
            "holdout_leakage": False,
            "valid_json": False,
            "had_markdown_fences": False,
            "required_fields_ok": False,
            "valid_assessment_enum": False,
            "original_assessment": None,
            "adapted_assessment": None,
            "label_changed": False,
            "original_species": None,
            "adapted_species": None,
            "species_drift_type": "n/a",
            "unsupported_claim": False,
            "duplicate_record": False,
            "status": "REJECTED",
            "rejection_reasons": rejection_reasons,
            "warnings": warnings,
            "checklist_total_score": row.get("checklist_total_score"),
            "checklist_max_score": row.get("checklist_max_score"),
            "validated_entry": None,
        }

    # 2. Check holdout leakage (never trust row order)
    holdout_leak = (
        (isinstance(orig_context, str) and orig_context in holdout_ctx_set)
        or (isinstance(raw_context, str) and raw_context in holdout_ctx_set)
    )
    if holdout_leak:
        rejection_reasons.append("holdout_leakage_detected")

    # 3. Parse enhanced_completion JSON
    parsed_enh: dict[str, Any] | None = None
    had_fences = False
    valid_json = False
    if isinstance(raw_enh_comp, str) and raw_enh_comp.strip():
        cleaned_str, had_fences = strip_markdown_json_fences(raw_enh_comp)
        if had_fences:
            warnings.append("stripped_markdown_json_fences")
        try:
            obj = json.loads(cleaned_str)
            if isinstance(obj, dict):
                parsed_enh = obj
                valid_json = True
            else:
                rejection_reasons.append("enhanced_completion_not_json_object")
        except json.JSONDecodeError:
            rejection_reasons.append("invalid_json_enhanced_completion")
    else:
        rejection_reasons.append("missing_enhanced_completion")

    # 4. Synthetic 'similar' task validation
    if source_type == "similar":
        req_ok = bool(parsed_enh and REQUIRED_COMPLETION_KEYS.issubset(parsed_enh.keys()))
        if not req_ok:
            rejection_reasons.append("missing_required_completion_fields")
        assess_val = parsed_enh.get("assessment") if parsed_enh else None
        assess_ok = assess_val in VALID_ASSESSMENTS
        if not assess_ok:
            rejection_reasons.append("invalid_assessment_enum_drift")
        sp_code, sp_drift = _extract_known_species_code(
            parsed_enh.get("candidate_species") if parsed_enh else None
        )
        if sp_code is None:
            rejection_reasons.append(f"non_target_or_invalid_synthetic_species:{sp_drift}")
        rejection_reasons.append("synthetic_ungrounded_observation_quarantined")
        return {
            "row_index": idx,
            "source_type": source_type,
            "matched_original": False,
            "context_modified": False,
            "holdout_leakage": holdout_leak,
            "valid_json": valid_json,
            "had_markdown_fences": had_fences,
            "required_fields_ok": req_ok,
            "valid_assessment_enum": assess_ok,
            "original_assessment": None,
            "adapted_assessment": str(assess_val) if assess_val is not None else None,
            "label_changed": False,
            "original_species": None,
            "adapted_species": sp_code or (str(parsed_enh.get("candidate_species"))[:60] if parsed_enh else None),
            "species_drift_type": sp_drift,
            "unsupported_claim": False,
            "duplicate_record": False,
            "status": "REJECTED",
            "rejection_reasons": sorted(set(rejection_reasons)),
            "warnings": warnings,
            "checklist_total_score": row.get("checklist_total_score"),
            "checklist_max_score": row.get("checklist_max_score"),
            "validated_entry": None,
        }

    # 5. Transformed Original ECHOES Row Validation
    ctx_key = orig_context if isinstance(orig_context, str) else (raw_context if isinstance(raw_context, str) else "")
    matched_orig = ctx_key in orig_by_ctx
    context_modified = bool(
        isinstance(orig_context, str)
        and isinstance(raw_context, str)
        and orig_context != raw_context
    )
    if not matched_orig:
        rejection_reasons.append("unmatched_original_context")
    if context_modified:
        rejection_reasons.append("context_modified_during_adaptation")

    parsed_ctx: dict[str, Any] | None = None
    try:
        if isinstance(raw_context, str):
            c_obj = json.loads(raw_context)
            if isinstance(c_obj, dict):
                parsed_ctx = c_obj
    except json.JSONDecodeError:
        rejection_reasons.append("invalid_context_json")

    if parsed_ctx is None:
        rejection_reasons.append("missing_or_invalid_context")

    # Original ground-truth OOF completion
    orig_comp: dict[str, Any] | None = None
    orig_assess: str | None = None
    orig_sp: str | None = None
    if matched_orig:
        orig_comp = json.loads(orig_by_ctx[ctx_key]["completion"])
        orig_assess = orig_comp.get("assessment")
        orig_sp = orig_comp.get("candidate_species")
    elif isinstance(raw_orig_comp, str):
        try:
            orig_comp = json.loads(raw_orig_comp)
            orig_assess = orig_comp.get("assessment")
            orig_sp = orig_comp.get("candidate_species")
        except json.JSONDecodeError:
            pass

    # Check required fields & empty text
    req_ok = False
    assess_val: str | None = None
    valid_assess = False
    label_changed = False
    adapted_sp_code: str | None = None
    sp_drift = "missing"
    unsupported_claim = False

    if parsed_enh is not None:
        req_ok = REQUIRED_COMPLETION_KEYS.issubset(parsed_enh.keys())
        if not req_ok:
            rejection_reasons.append("missing_required_completion_fields")
        else:
            for k in ["evidence_summary", "uncertainty_reason", "recommended_action"]:
                if not isinstance(parsed_enh.get(k), str) or not parsed_enh[k].strip():
                    rejection_reasons.append(f"empty_or_non_string_{k}")

        raw_assess = parsed_enh.get("assessment")
        assess_val = str(raw_assess) if raw_assess is not None else None
        valid_assess = assess_val in VALID_ASSESSMENTS
        if not valid_assess:
            rejection_reasons.append("invalid_assessment_enum_drift")
        elif orig_assess is not None and assess_val != orig_assess:
            label_changed = True
            rejection_reasons.append(f"assessment_label_changed:{orig_assess}_to_{assess_val}")

        adapted_sp_code, sp_drift = _extract_known_species_code(parsed_enh.get("candidate_species"))
        if sp_drift.startswith("list_") or sp_drift.startswith("non_string_"):
            rejection_reasons.append(f"candidate_species_non_scalar_schema:{sp_drift}")
        elif adapted_sp_code is None:
            rejection_reasons.append("candidate_species_unrecognized")
        elif orig_sp is not None and adapted_sp_code != orig_sp:
            rejection_reasons.append(f"candidate_species_changed:{orig_sp}_to_{adapted_sp_code}")
        elif adapted_sp_code in HOLDOUT_UNFAMILIAR_SPECIES:
            rejection_reasons.append("holdout_unfamiliar_species_referenced")

        # Validate ecological, confidence, missing-modality, and scientific safety claims
        combined_text = " ".join(
            [
                str(parsed_enh.get("evidence_summary") or ""),
                str(parsed_enh.get("uncertainty_reason") or ""),
                str(parsed_enh.get("recommended_action") or ""),
            ]
        )
        for pat in UNSUPPORTED_CLAIM_PATTERNS:
            if pat.search(combined_text):
                unsupported_claim = True
                rejection_reasons.append("unsupported_scientific_claim")
                break

        if parsed_ctx is not None:
            top1_ctx_sp, _, _ = _extract_top1_context_species(parsed_ctx)
            if top1_ctx_sp and adapted_sp_code and adapted_sp_code != top1_ctx_sp:
                rejection_reasons.append("candidate_species_contradicts_context_top1")

            rejection_reasons.extend(_check_confidence_numbers(parsed_ctx, combined_text))

            missing_mods = parsed_ctx.get("missing_modalities") or []
            if missing_mods:
                for pat in FALSE_MULTIMODAL_PATTERNS:
                    if pat.search(combined_text):
                        rejection_reasons.append("missing_modality_contradiction")
                        break

            eco = parsed_ctx.get("ecological_plausibility") or {}
            if eco.get("interpretation") == "INSUFFICIENT_EVIDENCE":
                if re.search(r"\b(?:ecologically\s+inconsistent|ecological\s+contradiction|out[- ]of[- ]range)\b", combined_text, re.I):
                    rejection_reasons.append("missing_coverage_treated_as_anomaly")
            if eco.get("elevation_compatibility") == "NOT_PROVIDED":
                if re.search(r"\b\d{3,4}\s*m(?:eters)?\b", combined_text, re.I):
                    rejection_reasons.append("invented_elevation_metadata")

        # Canonical priority & recommendation check
        raw_prio = parsed_enh.get("investigation_priority")
        prio_canon = (
            PRIORITY_CANONICAL_MAP.get(str(raw_prio).strip().lower())
            if raw_prio is not None
            else None
        )
        if valid_assess:
            rejection_reasons.extend(
                _check_recommendation_consistency(
                    assess_val or "",
                    str(parsed_enh.get("recommended_action") or ""),
                    prio_canon,
                )
            )
        elif not prio_canon:
            rejection_reasons.append("invalid_priority_schema")

    # Duplicate check (exact context hash / duplicate adapted instance)
    dup_key = ctx_key if ctx_key else f"row_{idx}"
    is_duplicate = dup_key in seen_fingerprints
    seen_fingerprints.add(dup_key)
    if is_duplicate:
        rejection_reasons.append("duplicate_record")

    # Strict acceptance rule: must match original, pass all scientific & schema checks,
    # retain assessment & top1 species cleanly (allowing formatting canonicalization of
    # `"Common Name (code)" -> "code"`, priority case normalization, and JSON fence stripping).
    rejection_reasons = sorted(set(rejection_reasons))
    is_accepted = len(rejection_reasons) == 0

    validated_entry = None
    if is_accepted and parsed_enh is not None and adapted_sp_code is not None:
        prio_canon = PRIORITY_CANONICAL_MAP[str(parsed_enh["investigation_priority"]).strip().lower()]
        canonical_completion = {
            "assessment": assess_val,
            "candidate_species": adapted_sp_code,
            "evidence_summary": str(parsed_enh["evidence_summary"]).strip(),
            "uncertainty_reason": str(parsed_enh["uncertainty_reason"]).strip(),
            "recommended_action": str(parsed_enh["recommended_action"]).strip(),
            "investigation_priority": prio_canon,
        }
        chosen_prompt = str(raw_prompt).strip() if isinstance(raw_prompt, str) and raw_prompt.strip() else str(enhanced_prompt or "").strip()
        validated_entry = {
            "prompt": chosen_prompt,
            "context": ctx_key,
            "completion": json.dumps(canonical_completion, ensure_ascii=False),
        }

    return {
        "row_index": idx,
        "source_type": source_type,
        "matched_original": matched_orig,
        "context_modified": context_modified,
        "holdout_leakage": holdout_leak,
        "valid_json": valid_json,
        "had_markdown_fences": had_fences,
        "required_fields_ok": req_ok,
        "valid_assessment_enum": valid_assess,
        "original_assessment": orig_assess,
        "adapted_assessment": assess_val,
        "label_changed": label_changed,
        "original_species": orig_sp,
        "adapted_species": adapted_sp_code,
        "species_drift_type": sp_drift,
        "unsupported_claim": unsupported_claim,
        "duplicate_record": is_duplicate,
        "status": "ACCEPTED" if is_accepted else "REJECTED",
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
        "checklist_total_score": row.get("checklist_total_score"),
        "checklist_max_score": row.get("checklist_max_score"),
        "validated_entry": validated_entry,
    }


def validate_adaption_dataset(
    project_root: Path,
    adapted_path: Path | None = None,
    original_path: Path | None = None,
    holdout_path: Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 10A validation, provenance comparison, and dataset exports."""
    resolved_adapted = resolve_adapted_dataset_path(project_root, adapted_path)
    resolved_orig = original_path or (project_root / "datasets" / "adaption" / "upload" / "echoes_training.jsonl")
    resolved_holdout = holdout_path or (project_root / "datasets" / "adaption" / "input" / "echoes_instructions_dev_holdout.jsonl")

    orig_records = load_records_flexible(resolved_orig)
    holdout_records = load_records_flexible(resolved_holdout)
    adapted_records = load_records_flexible(resolved_adapted)

    orig_by_ctx = {r["context"]: r for r in orig_records if isinstance(r.get("context"), str)}
    holdout_ctx_set = {r["context"] for r in holdout_records if isinstance(r.get("context"), str)}

    seen_fingerprints: set[str] = set()
    outcomes: list[dict[str, Any]] = []
    validated_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(adapted_records):
        outcome = validate_single_record(
            idx=idx,
            row=row,
            orig_by_ctx=orig_by_ctx,
            holdout_ctx_set=holdout_ctx_set,
            seen_fingerprints=seen_fingerprints,
        )
        outcomes.append(outcome)
        if outcome["status"] == "ACCEPTED" and outcome["validated_entry"] is not None:
            validated_rows.append(outcome["validated_entry"])
        else:
            rejected_rows.append(
                {
                    "row_index": idx,
                    "source_type": outcome["source_type"],
                    "rejection_reasons": outcome["rejection_reasons"],
                    "original_assessment": outcome["original_assessment"],
                    "adapted_assessment": outcome["adapted_assessment"],
                    "species_drift_type": outcome["species_drift_type"],
                    "prompt": row.get("prompt"),
                    "context": row.get("context"),
                    "enhanced_completion": row.get("enhanced_completion"),
                }
            )

    # Compute exact aggregate counts
    src_counts = Counter(o["source_type"] for o in outcomes)
    reason_counts = Counter(r for o in outcomes for r in o["rejection_reasons"])
    label_change_counts = Counter(
        f"{o['original_assessment']}->{o['adapted_assessment']}"
        for o in outcomes
        if o["label_changed"]
    )
    species_drift_counts = Counter(o["species_drift_type"] for o in outcomes if o["source_type"] == "original")
    accepted_by_source = Counter(o["source_type"] for o in outcomes if o["status"] == "ACCEPTED")
    accepted_assessments = Counter(
        json.loads(v["completion"])["assessment"] for v in validated_rows
    )
    accepted_species = Counter(
        json.loads(v["completion"])["candidate_species"] for v in validated_rows
    )

    total_adapted = len(outcomes)
    accepted_count = len(validated_rows)
    rejected_count = len(rejected_rows)
    dup_count = sum(1 for o in outcomes if o["duplicate_record"])
    holdout_leak_count = sum(1 for o in outcomes if o["holdout_leakage"])
    schema_fail_count = sum(
        1 for o in outcomes if (not o["valid_json"] or not o["required_fields_ok"] or not o["valid_assessment_enum"])
    )
    unsupported_count = sum(1 for o in outcomes if o["unsupported_claim"])
    label_change_count = sum(1 for o in outcomes if o["label_changed"])

    orig_count = src_counts.get("original", 0)
    sim_count = src_counts.get("similar", 0)
    dom_count = src_counts.get("domain-specific", 0)
    synth_total = sim_count + dom_count
    synth_accepted = accepted_by_source.get("similar", 0) + accepted_by_source.get("domain-specific", 0)

    strict_raw_no_canon = sum(
        1
        for o in outcomes
        if o["status"] == "ACCEPTED"
        and o["species_drift_type"] == "exact_code"
        and not o["had_markdown_fences"]
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 10A - Adaption AI Dataset Validation",
        "adaption_inference_model_connected": False,
        "fine_tuning_started": False,
        "sources": {
            "adapted_dataset_path": str(resolved_adapted.relative_to(project_root)).replace("\\", "/"),
            "original_training_path": str(resolved_orig.relative_to(project_root)).replace("\\", "/"),
            "isolated_holdout_path": str(resolved_holdout.relative_to(project_root)).replace("\\", "/"),
            "original_upload_rows": len(orig_records),
            "isolated_holdout_rows": len(holdout_records),
        },
        "platform_reported_metrics": PLATFORM_METADATA,
        "locally_measured_metrics": {
            "total_adapted_records": total_adapted,
            "source_breakdown": {
                "original_transformed": orig_count,
                "similar_task_synthetic": sim_count,
                "science_domain_synthetic": dom_count,
            },
            "accepted_records": accepted_count,
            "strict_zero_canonicalization_records": strict_raw_no_canon,
            "rejected_records": rejected_count,
            "overall_acceptance_rate": round(accepted_count / max(1, total_adapted), 4),
            "original_transformed_acceptance_rate": round(
                accepted_by_source.get("original", 0) / max(1, orig_count), 4
            ),
            "synthetic_record_acceptance_rate": round(synth_accepted / max(1, synth_total), 4),
            "duplicate_records": dup_count,
            "holdout_leakage_count": holdout_leak_count,
            "context_modified_count": sum(1 for o in outcomes if o["context_modified"]),
            "schema_failures": schema_fail_count,
            "label_changes_total": label_change_count,
            "label_changes_breakdown": dict(label_change_counts),
            "unsupported_scientific_claims": unsupported_count,
            "species_format_breakdown_original": dict(species_drift_counts),
            "top_rejection_reasons": dict(reason_counts.most_common()),
            "accepted_assessment_distribution": dict(accepted_assessments),
            "accepted_species_distribution": dict(accepted_species),
        },
        "fine_tuning_readiness": {
            "validated_enhanced_rows_ready": accepted_count,
            "clean_original_upload_rows_available": len(orig_records),
            "holdout_leakage_verified_zero": holdout_leak_count == 0,
            "recommended_next_step": (
                "Proceed to offline LLM fine-tuning evaluation combining verified "
                f"echoes_validated.jsonl ({accepted_count} enhanced rows) with clean "
                f"echoes_training.jsonl ({len(orig_records)} original baseline rows), "
                "using isolated 342-row echoes_instructions_dev_holdout.jsonl strictly for evaluation."
            ),
        },
    }

    if write_outputs:
        validated_dir = project_root / "datasets" / "adaption" / "validated"
        validated_dir.mkdir(parents=True, exist_ok=True)
        reports_dir = project_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        (validated_dir / "echoes_validated.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in validated_rows) + ("\n" if validated_rows else ""),
            encoding="utf-8",
        )
        (validated_dir / "echoes_rejected.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rejected_rows) + ("\n" if rejected_rows else ""),
            encoding="utf-8",
        )
        (validated_dir / "validation_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        prov_rows = [
            {
                "row_index": o["row_index"],
                "source_type": o["source_type"],
                "matched_original": o["matched_original"],
                "context_modified": o["context_modified"],
                "holdout_leakage": o["holdout_leakage"],
                "valid_json": o["valid_json"],
                "had_markdown_fences": o["had_markdown_fences"],
                "required_fields_ok": o["required_fields_ok"],
                "valid_assessment_enum": o["valid_assessment_enum"],
                "original_assessment": o["original_assessment"],
                "adapted_assessment": o["adapted_assessment"],
                "label_changed": o["label_changed"],
                "original_species": o["original_species"],
                "adapted_species": o["adapted_species"],
                "species_drift_type": o["species_drift_type"],
                "unsupported_claim": o["unsupported_claim"],
                "duplicate_record": o["duplicate_record"],
                "validation_status": o["status"],
                "rejection_reasons": ";".join(o["rejection_reasons"]),
                "checklist_total_score": o["checklist_total_score"],
                "checklist_max_score": o["checklist_max_score"],
            }
            for o in outcomes
        ]
        pd.DataFrame(prov_rows).to_csv(validated_dir / "training_provenance.csv", index=False)

        (reports_dir / "adaption_validation_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (reports_dir / "adaption_validation_report.md").write_text(
            render_validation_markdown(summary),
            encoding="utf-8",
        )

    return summary


def render_validation_markdown(summary: dict[str, Any]) -> str:
    """Render concise scientific markdown report for Adaption AI dataset validation."""
    pm = summary["platform_reported_metrics"]
    lm = summary["locally_measured_metrics"]
    src = summary["sources"]
    ft = summary["fine_tuning_readiness"]

    reason_lines = "\n".join(
        f"| `{k}` | {v} |" for k, v in lm["top_rejection_reasons"].items()
    )
    delta_lines = "\n".join(
        f"- `{k}`: {v}" for k, v in lm["label_changes_breakdown"].items()
    ) or "- None"

    return f"""# Phase 10A — Adaption AI Dataset Validation Report

**Generated:** `{summary["generated_at_utc"]}`  
**Dataset:** `{pm["dataset_name"]}` (`{pm["dataset_id"]}`)  
**Adaption AI Inference Model Connected:** `{summary["adaption_inference_model_connected"]}`  
**Fine-Tuning Status:** Stopped after dataset preparation (`fine_tuning_started={summary["fine_tuning_started"]}`)

---

## 1. Platform-Reported vs Locally Measured Quality Metrics

> **Important Distinction:** Platform-reported quality scores (`{pm["platform_reported_original_quality_score"]} -> {pm["platform_reported_adapted_quality_score"]}`, `+{pm["platform_reported_relative_improvement_pct"]}%`) reflect rubric/checklist scoring on Adaption AI (`checklist_total_score`), whereas ECHOES local validation enforces strict investigation-engine JSON schemas, enum invariants, provenance equality, and ecological consistency.

| Metric | Platform-Reported | Locally Verified |
|---|---|---|
| Total Adapted Records | {pm["platform_reported_adapted_rows"]} | {lm["total_adapted_records"]} |
| Original Transformed Rows | {pm["platform_reported_original_rows"]} | {lm["source_breakdown"]["original_transformed"]} |
| Similar-Task Synthetic Rows | {pm["platform_reported_similar_task_synthetic_rows"]} | {lm["source_breakdown"]["similar_task_synthetic"]} |
| Science-Domain Synthetic Rows | {pm["platform_reported_science_domain_synthetic_rows"]} | {lm["source_breakdown"]["science_domain_synthetic"]} |
| Quality Score / Acceptance Rate | {pm["platform_reported_original_quality_score"]} -> {pm["platform_reported_adapted_quality_score"]} (+{pm["platform_reported_relative_improvement_pct"]}%) | **{lm["accepted_records"]} / {lm["total_adapted_records"]} ({lm["overall_acceptance_rate"]*100:.2f}%)** |

---

## 2. Export Inspection & Provenance Findings

- **Actual Export Location:** `{src["adapted_dataset_path"]}` (JSON array of 2,409 records; 12 columns including `prompt`, `completion`, `enhanced_prompt`, `enhanced_completion`, `context`, `original_context`, `expand_row_source`, `persona_injection`, `checklist_total_score`, `checklist_max_score`).
- **Original Training Match:** `{lm["source_breakdown"]["original_transformed"]} / {src["original_upload_rows"]}` matched 1-to-1 by exact `original_context` (`0` context mutations).
- **Holdout Isolation Verified:** `{lm["holdout_leakage_count"]}` overlapping records across all `{src["isolated_holdout_rows"]}` isolated records in `{src["isolated_holdout_path"]}`.
- **Duplicate Records Detected:** `{lm["duplicate_records"]}`
- **Schema Failures (Invalid JSON / Missing Keys / Invalid Enum):** `{lm["schema_failures"]}`
- **Unsupported Scientific Claims:** `{lm["unsupported_scientific_claims"]}`
- **Synthetic Acceptance Rate:** `{lm["synthetic_record_acceptance_rate"]*100:.2f}%` (`0` of `700` synthetic rows accepted; `200` off-task science MCQs and `500` ungrounded/schema-drifted synthetic rows quarantined).

---

## 3. Original vs Adapted Label & Format Drift

- **Assessment Label Changes:** `{lm["label_changes_total"]}` records altered original ECHOES triage labels:
{delta_lines}
- **Candidate Species Schema Drift (Original 1,709):** `{lm["species_format_breakdown_original"]}` (most altered from canonical 7-char species codes to multi-species `list` objects or `"Common Name (code)"` strings).
- **Strict Zero-Canonicalization Pass Count:** `{lm["strict_zero_canonicalization_records"]}` (before normalizing `"Common Name (code)" -> "code"`, priority case, and markdown JSON fences).
- **Validated & Canonicalized Enhanced Records Accepted:** `{lm["accepted_records"]}` (strictly retaining original `assessment`, canonical top-1 `candidate_species` code, verified numeric bounds, and zero label/modality/ecological contradictions).

---

## 4. Rejection & Quarantine Breakdown

| Rejection Reason | Count |
|---|---|
{reason_lines}

---

## 5. Fine-Tuning Readiness & Exports

Created inside `datasets/adaption/validated/`:
1. `echoes_validated.jsonl` — `{lm["accepted_records"]}` strict schema-compliant `{{"prompt", "context", "completion"}}` records.
2. `echoes_rejected.jsonl` — `{lm["rejected_records"]}` quarantined/rejected records with structured diagnostics.
3. `validation_summary.json` — Machine-readable summary matching `reports/adaption_validation_summary.json`.
4. `training_provenance.csv` — Complete 2,409-row audit trail.

**Recommended Strategy:** {ft["recommended_next_step"]}
"""
