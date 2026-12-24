"""Run incremental holdout evaluation comparing Deterministic, Base Gemma 3 4B, and Adaption LoRA."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache_llm"))

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.evaluator import (
    compute_approach_metrics,
    run_deterministic_on_record,
    sanitize_representative_examples,
    verify_holdout_isolation,
)
from echoes.adaption.guardrails import validate_llm_output
from echoes.adaption.local_inference import AdaptionLocalLLM, inspect_adapter_bundle


def _load_ckpt(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        out[int(obj["index"])] = obj
    return out


def _append_ckpt(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Deterministic vs Base Gemma vs Adaption LoRA.")
    parser.add_argument("--holdout", type=Path, default=PROJECT_ROOT / "datasets/adaption/input/echoes_instructions_dev_holdout.jsonl")
    parser.add_argument("--adapter-dir", type=Path, default=PROJECT_ROOT / "models/trained/adaption/extracted")
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "reports/adaption_eval_runs")
    parser.add_argument("--limit", type=int, default=342)
    parser.add_argument("--max-new-tokens", type=int, default=360)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--base-limit", type=int, default=None, help="Optional smaller limit for slow unadapted base model.")
    parser.add_argument("--interleave", action="store_true", default=True, help="Interleave image and audio holdout splits.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_files = [
        PROJECT_ROOT / "datasets/adaption/final/echoes_finetune.jsonl",
        PROJECT_ROOT / "datasets/adaption/input/echoes_instructions_dev_train.jsonl",
        PROJECT_ROOT / "datasets/adaption/upload/echoes_training.jsonl",
    ]
    isolation = verify_holdout_isolation(args.holdout, train_files)
    if not isolation["isolated"]:
        raise RuntimeError(f"Holdout leakage detected: {isolation}")

    all_records = [
        json.loads(ln)
        for ln in args.holdout.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.interleave:
        img_recs = [r for r in all_records if json.loads(r["context"]).get("observed_modality") == "image"]
        aud_recs = [r for r in all_records if json.loads(r["context"]).get("observed_modality") == "audio"]
        ordered: list[dict] = []
        for i in range(max(len(img_recs), len(aud_recs))):
            if i < len(img_recs):
                ordered.append(img_recs[i])
            if i < len(aud_recs):
                ordered.append(aud_recs[i])
        all_records = ordered
    records = all_records[: args.limit]
    total_target = len(records)
    base_target = min(total_target, args.base_limit) if args.base_limit is not None else total_target

    args.run_dir.mkdir(parents=True, exist_ok=True)
    det_ckpt = args.run_dir / "deterministic_eval.jsonl"
    base_ckpt = args.run_dir / "base_gemma_eval.jsonl"
    ft_ckpt = args.run_dir / "finetuned_lora_eval.jsonl"

    if not args.resume:
        for p in (det_ckpt, base_ckpt, ft_ckpt):
            if p.exists():
                p.unlink()

    det_map = _load_ckpt(det_ckpt)
    base_map = _load_ckpt(base_ckpt)
    ft_map = _load_ckpt(ft_ckpt)

    # Approach A: Deterministic engine
    for idx, rec in enumerate(records):
        if idx in det_map:
            continue
        ctx = json.loads(rec["context"])
        ref = json.loads(rec["completion"])
        res = run_deterministic_on_record(rec)
        res.update(
            {
                "index": idx,
                "modality": ctx.get("observed_modality"),
                "ref_assessment": ref.get("assessment"),
                "ref_species": ref.get("candidate_species"),
                "ref_priority_raw": ref.get("investigation_priority"),
                "ref_action": ref.get("recommended_action"),
            }
        )
        det_map[idx] = res
        _append_ckpt(det_ckpt, res)
    print(f"DETERMINISTIC_DONE: {len(det_map)}/{total_target}", flush=True)

    # Load 4-bit GPU model once for C (Fine-Tuned) and B (Base via disable_adapter())
    bundle_info = inspect_adapter_bundle(args.adapter_dir)
    llm = AdaptionLocalLLM(args.adapter_dir, max_new_tokens=args.max_new_tokens)
    load_status = llm.load()
    print("LLM_LOADED:", json.dumps(load_status), flush=True)

    # Approach C: Adaption Fine-Tuned LoRA
    for idx, rec in enumerate(records):
        if idx in ft_map:
            continue
        ctx = json.loads(rec["context"])
        ref = json.loads(rec["completion"])
        gen = llm.generate(rec["prompt"], rec["context"], mode="finetuned")
        val = validate_llm_output(gen["raw_text"], ctx, strict_triage_match=False)
        parsed = val.parsed_json or {}
        row = {
            "index": idx,
            "modality": ctx.get("observed_modality"),
            "ref_assessment": ref.get("assessment"),
            "ref_species": ref.get("candidate_species"),
            "ref_priority_raw": ref.get("investigation_priority"),
            "ref_action": ref.get("recommended_action"),
            "ok": gen["ok"],
            "error": gen["error"],
            "raw_text": gen["raw_text"],
            "latency_ms": gen["latency_ms"],
            "input_tokens": gen["input_tokens"],
            "output_tokens": gen["output_tokens"],
            "peak_vram_mb": gen["peak_vram_mb"],
            "sys_rss_mb": gen["sys_rss_mb"],
            "raw_json_valid": val.raw_json_valid,
            "cleaned_json_valid": val.cleaned_json_valid,
            "schema_valid": val.schema_valid,
            "passed_guardrails": val.passed_guardrails,
            "had_markdown_fences": val.had_markdown_fences,
            "pred_assessment": val.canonical_assessment,
            "pred_species": val.canonical_species,
            "pred_priority": val.canonical_priority,
            "pred_action": parsed.get("recommended_action"),
            "unsupported_species_claim": val.unsupported_species_claim,
            "invented_or_mismatched_confidence": val.invented_or_mismatched_confidence,
            "unsupported_ecological_claim": val.unsupported_ecological_claim,
            "unsupported_discovery_claim": val.unsupported_discovery_claim,
            "missing_evidence_error": val.missing_evidence_error,
            "rejection_reasons": val.rejection_reasons,
            "parsed_json": val.parsed_json,
        }
        ft_map[idx] = row
        _append_ckpt(ft_ckpt, row)
        if (idx + 1) % args.checkpoint_interval == 0 or (idx + 1) == total_target:
            print(f"FT_PROGRESS: {len(ft_map)}/{total_target} (last {gen['latency_ms']} ms)", flush=True)

    # Approach B: Original Base Gemma (without adapter)
    if not args.skip_base:
        for idx, rec in enumerate(records[:base_target]):
            if idx in base_map:
                continue
            ctx = json.loads(rec["context"])
            ref = json.loads(rec["completion"])
            gen = llm.generate(rec["prompt"], rec["context"], mode="base")
            val = validate_llm_output(gen["raw_text"], ctx, strict_triage_match=False)
            parsed = val.parsed_json or {}
            row = {
                "index": idx,
                "modality": ctx.get("observed_modality"),
                "ref_assessment": ref.get("assessment"),
                "ref_species": ref.get("candidate_species"),
                "ref_priority_raw": ref.get("investigation_priority"),
                "ref_action": ref.get("recommended_action"),
                "ok": gen["ok"],
                "error": gen["error"],
                "raw_text": gen["raw_text"],
                "latency_ms": gen["latency_ms"],
                "input_tokens": gen["input_tokens"],
                "output_tokens": gen["output_tokens"],
                "peak_vram_mb": gen["peak_vram_mb"],
                "sys_rss_mb": gen["sys_rss_mb"],
                "raw_json_valid": val.raw_json_valid,
                "cleaned_json_valid": val.cleaned_json_valid,
                "schema_valid": val.schema_valid,
                "passed_guardrails": val.passed_guardrails,
                "had_markdown_fences": val.had_markdown_fences,
                "pred_assessment": val.canonical_assessment,
                "pred_species": val.canonical_species,
                "pred_priority": val.canonical_priority,
                "pred_action": parsed.get("recommended_action"),
                "unsupported_species_claim": val.unsupported_species_claim,
                "invented_or_mismatched_confidence": val.invented_or_mismatched_confidence,
                "unsupported_ecological_claim": val.unsupported_ecological_claim,
                "unsupported_discovery_claim": val.unsupported_discovery_claim,
                "missing_evidence_error": val.missing_evidence_error,
                "rejection_reasons": val.rejection_reasons,
                "parsed_json": val.parsed_json,
            }
            base_map[idx] = row
            _append_ckpt(base_ckpt, row)
            if (idx + 1) % args.checkpoint_interval == 0 or (idx + 1) == base_target:
                print(f"BASE_PROGRESS: {len(base_map)}/{base_target} (last {gen['latency_ms']} ms)", flush=True)

    det_rows = [det_map[i] for i in sorted(det_map)]
    ft_rows = [ft_map[i] for i in sorted(ft_map)]
    base_rows = [base_map[i] for i in sorted(base_map)]

    ts_path = args.adapter_dir / "trainer_state.json"
    training_curve = []
    if ts_path.is_file():
        ts_obj = json.loads(ts_path.read_text(encoding="utf-8"))
        training_curve = [
            {k: h[k] for k in ("step", "epoch", "loss", "eval_loss", "learning_rate") if k in h}
            for h in (ts_obj.get("log_history") or [])
            if "loss" in h or "eval_loss" in h
        ]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": "fcd9a25e-8d04-4d6e-aa16-79d85514d509",
        "dataset_id": "b8e77853-e39d-4f4f-8c38-4056b9a72620",
        "holdout_total_records": 342,
        "holdout_isolation": isolation,
        "adapter_bundle": bundle_info,
        "runtime_load_status": load_status,
        "platform_reported_win_rate": 0.9535,
        "training_curve": training_curve,
        "approaches": {
            "deterministic": compute_approach_metrics(det_rows),
            "base_gemma_3_4b": compute_approach_metrics(base_rows),
            "adaption_finetuned_lora": compute_approach_metrics(ft_rows),
        },
        "representative_examples": sanitize_representative_examples(det_rows, base_rows, ft_rows, records),
    }

    out_json = PROJECT_ROOT / "reports/phase13f_adaption_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write model comparison CSV
    out_csv = PROJECT_ROOT / "reports/phase13f_model_comparison.csv"
    metric_keys = [
        "evaluated_count",
        "valid_json_rate_raw",
        "valid_json_rate_cleaned",
        "required_schema_compliance_rate",
        "guardrail_pass_rate",
        "assessment_agreement",
        "candidate_species_agreement",
        "investigation_priority_agreement_canonical",
        "recommended_action_agreement_exact",
        "recommended_action_agreement_family",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "unsupported_species_claim_rate",
        "invented_or_mismatched_confidence_rate",
        "unsupported_ecological_claim_rate",
        "missing_evidence_handling_rate",
        "unsupported_discovery_claim_rate",
        "generation_failure_or_fallback_rate",
        "avg_latency_ms",
        "p50_latency_ms",
        "p95_latency_ms",
        "peak_gpu_memory_mb",
        "scientific_consistency_score",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "deterministic", "base_gemma_3_4b", "adaption_finetuned_lora"])
        for mk in metric_keys:
            writer.writerow(
                [
                    mk,
                    summary["approaches"]["deterministic"].get(mk, ""),
                    summary["approaches"]["base_gemma_3_4b"].get(mk, ""),
                    summary["approaches"]["adaption_finetuned_lora"].get(mk, ""),
                ]
            )
    print("SUMMARY_WRITTEN:", out_json, out_csv, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
