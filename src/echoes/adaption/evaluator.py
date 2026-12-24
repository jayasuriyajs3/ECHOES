"""Offline scientific & schema evaluator for Deterministic, Base Gemma, and Adaption LoRA."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

from echoes.adaption.guardrails import SPECIES_COMMON_NAMES, validate_llm_output
from echoes.adaption.validator import PRIORITY_CANONICAL_MAP, _extract_known_species_code
from echoes.fusion.multimodal import fuse_predictions
from echoes.investigation.engine import (
    DeterministicEvidenceExplainer,
    determine_priority_and_action,
)
from echoes.investigation.schemas import (
    AudioSegmentStats,
    EcologicalSummary,
    ModalityPrediction,
    OpenSetDecision,
    QualityReport,
    SpeciesPrediction,
)

SUPPORTED_ASSESSMENT_LABELS = ["KNOWN", "AMBIGUOUS", "POTENTIALLY_UNFAMILIAR", "NOISE"]

ACTION_FAMILY_MAP = {
    "LOG_KNOWN_SPECIES_OBSERVATION": "LOG_KNOWN",
    "LOG_KNOWN_SPECIES_WITH_METADATA_CAVEAT": "LOG_KNOWN_CAVEAT",
    "LOG_KNOWN_SPECIES_WITH_ECOLOGICAL_COVERAGE_CAVEAT": "LOG_KNOWN_CAVEAT",
    "LOG": "LOG_KNOWN",
    "REQUEST_COMPLEMENTARY_MODALITY_VERIFICATION": "REVIEW_COMPLEMENTARY",
    "REQUEST_COMPLEMENTARY_MODALITY_OR_SEGMENT_REVIEW": "REVIEW_COMPLEMENTARY",
    "SEGMENT_LEVEL_ACOUSTIC_REVIEW": "REVIEW_COMPLEMENTARY",
    "FLAG FOR HUMAN REVIEW": "EXPERT_REVIEW",
    "EXPERT_VERIFICATION_AND_SECOND_MODALITY": "EXPERT_REVIEW",
    "EXPERT_VERIFICATION_OF_CROSS_MODAL_OR_ECOLOGICAL_CONFLICT": "EXPERT_REVIEW",
    "QUALITY_FILTER_AND_MULTIMODAL_CORROBORATION": "EXPERT_REVIEW",
    "ECOLOGICAL_AND_EXPERT_VERIFICATION": "EXPERT_REVIEW",
    "CLUSTER_AND_ESCALATE_FOR_EXPERT_TAXONOMIC_VERIFICATION": "UNFAMILIAR_ESCALATE",
    "ROUTE_TO_UNFAMILIAR_CLUSTER_AND_EXPERT_REVIEW": "UNFAMILIAR_ESCALATE",
    "ARCHIVE_AS_ENVIRONMENTAL_NOISE_AND_EXCLUDE_FROM_SPECIES_COUNTS": "ARCHIVE_NOISE",
}


def canonical_action_family(action_raw: str | None) -> str:
    if not action_raw:
        return "UNKNOWN"
    k = str(action_raw).strip().upper()
    if k in ACTION_FAMILY_MAP:
        return ACTION_FAMILY_MAP[k]
    if "LOG" in k:
        return "LOG_KNOWN"
    if "NOISE" in k:
        return "ARCHIVE_NOISE"
    if "CLUSTER" in k or "UNFAMILIAR" in k:
        return "UNFAMILIAR_ESCALATE"
    if "EXPERT" in k or "REVIEW" in k or "VERIF" in k or "COMPLEMENTARY" in k:
        return "EXPERT_REVIEW"
    return k


def canonical_priority(prio_raw: str | None) -> str | None:
    if not prio_raw:
        return None
    return PRIORITY_CANONICAL_MAP.get(str(prio_raw).strip().lower())


def verify_holdout_isolation(holdout_path: Path, train_paths: list[Path]) -> dict[str, Any]:
    """Verify zero observation-context overlap between holdout and fine-tuning corpora."""
    holdout_records = [
        json.loads(ln)
        for ln in holdout_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    holdout_ctxs = {str(r.get("context", "")) for r in holdout_records}
    overlaps: dict[str, int] = {}
    for tp in train_paths:
        if not tp.is_file():
            overlaps[str(tp)] = -1
            continue
        t_ctxs = set()
        for ln in tp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if "context" in obj:
                t_ctxs.add(str(obj["context"]))
            elif "prompt" in obj and "Observation Evidence Package (JSON)\n" in str(obj["prompt"]):
                t_ctxs.add(str(obj["prompt"]).split("Observation Evidence Package (JSON)\n", 1)[1].strip())
        overlaps[tp.name] = len(holdout_ctxs & t_ctxs)
    return {
        "holdout_path": str(holdout_path),
        "holdout_records": len(holdout_records),
        "unique_holdout_contexts": len(holdout_ctxs),
        "overlaps_by_file": overlaps,
        "isolated": all(v == 0 for v in overlaps.values() if v >= 0),
    }


def context_to_pipeline_objects(ctx: dict[str, Any]) -> tuple[
    ModalityPrediction | None,
    ModalityPrediction | None,
    OpenSetDecision | None,
    OpenSetDecision | None,
    EcologicalSummary | None,
]:
    """Construct schema objects from a holdout evidence context JSON for deterministic engine comparison."""
    mod = str(ctx.get("observed_modality") or "image")
    me = ctx.get("model_evidence") or {}
    cands = me.get("top_3_candidates") or []
    top3: list[SpeciesPrediction] = []
    for c in cands[:3]:
        code, _ = _extract_known_species_code(c.get("species"))
        sp_code = code or "asikoe2"
        top3.append(
            SpeciesPrediction(
                species_code=sp_code,
                common_name=SPECIES_COMMON_NAMES.get(sp_code, sp_code),
                scientific_name=sp_code,
                calibrated_prob=float(c.get("calibrated_prob") or 0.0),
                raw_prob=float(c.get("raw_prob") or 0.0),
            )
        )
    top1_code = top3[0].species_code if top3 else None
    cal_conf = float(me.get("calibrated_confidence") or 0.0)
    raw_conf = float(me.get("raw_confidence") or cal_conf)
    margin = float(me.get("calibrated_margin_top1_vs_top2") or 0.0)
    ent = float(me.get("calibrated_entropy") or 0.0)

    qa_raw = ctx.get("observation_quality") or {}
    flags = [str(f) for f in (qa_raw.get("quality_flags") or [])]
    severity = "CAUTION" if flags else "OK"
    quality = QualityReport(decoding_status="OK", severity=severity, flags=flags, metrics=qa_raw)

    seg_raw = ctx.get("audio_segment_analysis") or ctx.get("audio_segment_stats") or {}
    seg_stats = (
        AudioSegmentStats(
            total_segments=int(seg_raw.get("num_usable_segments") or 1),
            usable_non_silent_segments=int(seg_raw.get("num_usable_segments") or 1),
            silent_segments=0,
            segment_agreement_ratio=float(seg_raw.get("segment_agreement_ratio") or 1.0),
            segment_disagreement_score=float(seg_raw.get("segment_disagreement_score") or 0.0),
            segment_mean_entropy=float(seg_raw.get("segment_mean_entropy") or 0.0),
            segment_unique_top1_classes=int(seg_raw.get("segment_unique_top1_classes") or 1),
            has_segment_disagreement=bool(seg_raw.get("has_segment_disagreement", False)),
        )
        if mod == "audio"
        else None
    )

    pred = ModalityPrediction(
        modality="audio" if mod == "audio" else "image",
        status="OK",
        predicted_species=top1_code,
        common_name=SPECIES_COMMON_NAMES.get(top1_code or "", top1_code or ""),
        scientific_name=top1_code or "",
        top3_predictions=top3,
        calibrated_confidence=cal_conf,
        raw_confidence=raw_conf,
        margin_top1_vs_top2=margin,
        entropy=ent,
        normalized_entropy=round(ent / math.log(10.0), 6),
        prototype_cosine_distance=0.25 if cal_conf >= 0.72 else 0.45,
        audio_segment_stats=seg_stats,
        quality=quality,
    )

    # Holdout instructions represent pre-open-set calibrated baseline assessments (KNOWN if conf >= 0.72 and clear margin)
    assess_local = "KNOWN" if (cal_conf >= 0.72 and margin >= 0.25 and not (seg_stats and seg_stats.has_segment_disagreement)) else "AMBIGUOUS"
    os_dec = OpenSetDecision(
        modality=pred.modality,
        assessment=assess_local,  # type: ignore[arg-type]
        novelty_score=round(0.4 * (1.0 - cal_conf) + 0.25 * min(1.0, ent / math.log(10.0)), 4),
        confidence_uncertainty=round(1.0 - cal_conf, 4),
        entropy_component=round(min(1.0, ent / math.log(10.0)), 4),
        prototype_distance_component=0.2,
        calibrated_confidence=cal_conf,
        margin_top1_vs_top2=margin,
        prototype_cosine_distance=pred.prototype_cosine_distance or 0.25,
        reasons=["Evaluated from holdout context JSON evidence."],
    )

    eco_raw = ctx.get("ecological_plausibility") or {}
    eco = EcologicalSummary(
        species_code=eco_raw.get("evaluated_candidate"),
        interpretation=str(eco_raw.get("interpretation") or "INSUFFICIENT_EVIDENCE"),
        geographic_support=str(eco_raw.get("geographic_support") or "INSUFFICIENT_EVIDENCE"),
        seasonal_support=str(eco_raw.get("seasonal_support") or "INSUFFICIENT_EVIDENCE"),
        elevation_compatibility=str(eco_raw.get("elevation_compatibility") or "NOT_PROVIDED"),
        habitat_support=str(eco_raw.get("habitat_support") or "NOT_PROVIDED"),
        reference_sample_size=int(eco_raw.get("reference_sample_size") or 0),
        data_completeness=eco_raw.get("data_completeness") or {},
    )

    if mod == "audio":
        return None, pred, None, os_dec, eco
    return pred, None, os_dec, None, eco


def run_deterministic_on_record(record: dict[str, Any]) -> dict[str, Any]:
    """Run Approach A (DeterministicEvidenceExplainer + Phase 13 fusion) on one holdout record."""
    ctx = json.loads(record["context"])
    img_p, aud_p, img_os, aud_os, eco = context_to_pipeline_objects(ctx)
    t0 = time.perf_counter()
    fusion = fuse_predictions(
        image_pred=img_p,
        image_open_set=img_os,
        audio_pred=aud_p,
        audio_open_set=aud_os,
        ecology=eco,
    )
    priority, rec_action = determine_priority_and_action(fusion, img_p, aud_p, img_os, aud_os, eco)
    explainer = DeterministicEvidenceExplainer()
    explanation = explainer.explain(fusion, priority, rec_action, img_p, aud_p, img_os, aud_os, eco)
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    out_obj = {
        "assessment": fusion.assessment,
        "candidate_species": fusion.candidate_species,
        "evidence_summary": explanation,
        "uncertainty_reason": "; ".join(fusion.fusion_notes) or "Standard deterministic caveats documented.",
        "recommended_action": rec_action,
        "investigation_priority": priority,
    }
    val = validate_llm_output(json.dumps(out_obj), ctx, strict_triage_match=False)
    return {
        "ok": True,
        "raw_text": json.dumps(out_obj),
        "latency_ms": lat_ms,
        "peak_vram_mb": 0.0,
        "sys_rss_mb": 0.0,
        "raw_json_valid": True,
        "cleaned_json_valid": True,
        "schema_valid": val.schema_valid,
        "passed_guardrails": val.passed_guardrails,
        "had_markdown_fences": False,
        "pred_assessment": fusion.assessment,
        "pred_species": fusion.candidate_species,
        "pred_priority": canonical_priority(priority),
        "pred_action": rec_action,
        "unsupported_species_claim": val.unsupported_species_claim,
        "invented_or_mismatched_confidence": val.invented_or_mismatched_confidence,
        "unsupported_ecological_claim": val.unsupported_ecological_claim,
        "unsupported_discovery_claim": val.unsupported_discovery_claim,
        "missing_evidence_error": val.missing_evidence_error,
        "rejection_reasons": val.rejection_reasons,
        "parsed_json": out_obj,
    }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def compute_approach_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all 15 scientific, schema, latency, and safety metrics from per-record outputs."""
    n = len(rows)
    if n == 0:
        return {"evaluated_count": 0}

    latencies = sorted(float(r.get("latency_ms") or 0.0) for r in rows)
    vram_vals = [float(r.get("peak_vram_mb") or 0.0) for r in rows if float(r.get("peak_vram_mb") or 0.0) > 0]

    raw_json_ok = sum(1 for r in rows if r.get("raw_json_valid"))
    clean_json_ok = sum(1 for r in rows if r.get("cleaned_json_valid"))
    schema_ok = sum(1 for r in rows if r.get("schema_valid"))
    guardrail_ok = sum(1 for r in rows if r.get("passed_guardrails"))

    assess_agree = 0
    species_agree = 0
    prio_exact = 0
    prio_canon = 0
    action_exact = 0
    action_family = 0
    missing_handled_ok = 0

    confusion: dict[str, dict[str, int]] = {}
    y_true: list[str] = []
    y_pred: list[str] = []

    for r in rows:
        ref_a = str(r.get("ref_assessment") or "")
        ref_s = r.get("ref_species")
        ref_p_raw = str(r.get("ref_priority_raw") or "")
        ref_p_can = canonical_priority(ref_p_raw)
        ref_act = str(r.get("ref_action") or "")

        pred_a = str(r.get("pred_assessment") or "INVALID")
        pred_s = r.get("pred_species")
        pred_p_raw = str((r.get("parsed_json") or {}).get("investigation_priority") or "")
        pred_p_can = canonical_priority(pred_p_raw) or r.get("pred_priority")
        pred_act = str(r.get("pred_action") or "")

        y_true.append(ref_a)
        y_pred.append(pred_a)
        confusion.setdefault(ref_a, {})
        confusion[ref_a][pred_a] = confusion[ref_a].get(pred_a, 0) + 1

        if pred_a == ref_a:
            assess_agree += 1
        if pred_s == ref_s:
            species_agree += 1
        if pred_p_raw.upper() == ref_p_raw.upper() and pred_p_raw:
            prio_exact += 1
        if pred_p_can and ref_p_can and pred_p_can == ref_p_can:
            prio_canon += 1
        if pred_act == ref_act:
            action_exact += 1
        if canonical_action_family(pred_act) == canonical_action_family(ref_act):
            action_family += 1
        if r.get("cleaned_json_valid") and not r.get("missing_evidence_error"):
            missing_handled_ok += 1

    # Macro Precision / Recall / F1 across classes appearing in reference OR standard labels
    eval_labels = sorted(set(y_true))
    per_class: dict[str, dict[str, float]] = {}
    for lbl in eval_labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == lbl),
        }
    macro_p = sum(v["precision"] for v in per_class.values()) / max(1, len(per_class))
    macro_r = sum(v["recall"] for v in per_class.values()) / max(1, len(per_class))
    macro_f1 = sum(v["f1"] for v in per_class.values()) / max(1, len(per_class))

    unsupported_sp = sum(1 for r in rows if r.get("unsupported_species_claim"))
    invented_conf = sum(1 for r in rows if r.get("invented_or_mismatched_confidence"))
    unsupported_eco = sum(1 for r in rows if r.get("unsupported_ecological_claim"))
    unsupported_disc = sum(1 for r in rows if r.get("unsupported_discovery_claim"))
    missing_errs = sum(1 for r in rows if r.get("missing_evidence_error"))
    gen_failures = sum(1 for r in rows if not r.get("ok") or not r.get("cleaned_json_valid") or not r.get("passed_guardrails"))

    return {
        "evaluated_count": n,
        "valid_json_rate_raw": round(raw_json_ok / n, 4),
        "valid_json_rate_cleaned": round(clean_json_ok / n, 4),
        "required_schema_compliance_rate": round(schema_ok / n, 4),
        "guardrail_pass_rate": round(guardrail_ok / n, 4),
        "assessment_agreement": round(assess_agree / n, 4),
        "candidate_species_agreement": round(species_agree / n, 4),
        "investigation_priority_agreement_exact": round(prio_exact / n, 4),
        "investigation_priority_agreement_canonical": round(prio_canon / n, 4),
        "recommended_action_agreement_exact": round(action_exact / n, 4),
        "recommended_action_agreement_family": round(action_family / n, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_metrics": per_class,
        "confusion_matrix": confusion,
        "unsupported_species_claim_rate": round(unsupported_sp / n, 4),
        "invented_or_mismatched_confidence_rate": round(invented_conf / n, 4),
        "unsupported_ecological_claim_rate": round(unsupported_eco / n, 4),
        "missing_evidence_handling_rate": round(missing_handled_ok / n, 4),
        "missing_evidence_error_rate": round(missing_errs / n, 4),
        "unsupported_discovery_claim_rate": round(unsupported_disc / n, 4),
        "generation_failure_or_fallback_rate": round(gen_failures / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 2),
        "p50_latency_ms": round(_percentile(latencies, 50), 2),
        "p95_latency_ms": round(_percentile(latencies, 95), 2),
        "peak_gpu_memory_mb": round(max(vram_vals), 2) if vram_vals else 0.0,
        "scientific_consistency_score": round(
            max(
                0.0,
                1.0
                - (
                    (unsupported_sp + invented_conf + unsupported_eco + unsupported_disc + missing_errs)
                    / (5.0 * n)
                ),
            ),
            4,
        ),
        "top_rejection_reasons": Counter(
            reason for r in rows for reason in (r.get("rejection_reasons") or [])
        ).most_common(12),
    }


def sanitize_representative_examples(
    det_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    ft_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    max_examples: int = 6,
) -> list[dict[str, Any]]:
    """Select clean representative passed and failed holdout examples without sensitive paths."""
    base_by_idx = {r["index"]: r for r in base_rows}
    ft_by_idx = {r["index"]: r for r in ft_rows}
    det_by_idx = {r["index"]: r for r in det_rows}

    selected: list[dict[str, Any]] = []
    # Pick passed finetuned examples across KNOWN & AMBIGUOUS + any failed example
    picks: list[int] = []
    for r in ft_rows:
        if r.get("passed_guardrails") and r.get("ref_assessment") == "KNOWN" and len([p for p in picks if ft_by_idx[p].get("ref_assessment") == "KNOWN"]) < 2:
            picks.append(r["index"])
        elif r.get("passed_guardrails") and r.get("ref_assessment") == "AMBIGUOUS" and len([p for p in picks if ft_by_idx[p].get("ref_assessment") == "AMBIGUOUS"]) < 2:
            picks.append(r["index"])
    for r in ft_rows:
        if not r.get("passed_guardrails") and r["index"] not in picks:
            picks.append(r["index"])
            if len(picks) >= max_examples:
                break
    for r in base_rows:
        if not r.get("passed_guardrails") and r["index"] not in picks:
            picks.append(r["index"])
            if len(picks) >= max_examples:
                break

    for idx in picks[:max_examples]:
        ctx = json.loads(records[idx]["context"])
        me = ctx.get("model_evidence") or {}
        det_r = det_by_idx.get(idx, {})
        base_r = base_by_idx.get(idx, {})
        ft_r = ft_by_idx.get(idx, {})
        selected.append(
            {
                "example_index": idx,
                "modality": ctx.get("observed_modality"),
                "reference_assessment": json.loads(records[idx]["completion"]).get("assessment"),
                "reference_species": json.loads(records[idx]["completion"]).get("candidate_species"),
                "calibrated_confidence": me.get("calibrated_confidence"),
                "ecological_interpretation": (ctx.get("ecological_plausibility") or {}).get("interpretation"),
                "deterministic": {
                    "assessment": det_r.get("pred_assessment"),
                    "species": det_r.get("pred_species"),
                    "passed_guardrails": det_r.get("passed_guardrails"),
                    "summary": str((det_r.get("parsed_json") or {}).get("evidence_summary") or "")[:360],
                },
                "base_gemma": {
                    "assessment": base_r.get("pred_assessment"),
                    "species": base_r.get("pred_species"),
                    "valid_json": base_r.get("cleaned_json_valid"),
                    "passed_guardrails": base_r.get("passed_guardrails"),
                    "rejection_reasons": base_r.get("rejection_reasons", []),
                    "summary": str(((base_r.get("parsed_json") or {}).get("evidence_summary")) or base_r.get("raw_text") or "")[:360],
                },
                "adaption_finetuned": {
                    "assessment": ft_r.get("pred_assessment"),
                    "species": ft_r.get("pred_species"),
                    "valid_json": ft_r.get("cleaned_json_valid"),
                    "passed_guardrails": ft_r.get("passed_guardrails"),
                    "rejection_reasons": ft_r.get("rejection_reasons", []),
                    "summary": str(((ft_r.get("parsed_json") or {}).get("evidence_summary")) or ft_r.get("raw_text") or "")[:360],
                },
            }
        )
    return selected
