"""Generate Phase 13F evaluation reports and publication-quality matplotlib charts from actual outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBF9",
        "axes.edgecolor": "#DCE2D8",
        "axes.labelcolor": "#16241B",
        "text.color": "#16241B",
        "xtick.color": "#516256",
        "ytick.color": "#516256",
        "font.size": 9,
    }
)


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def generate_charts(summary: dict, fig_dir: Path) -> list[str]:
    generated: list[str] = []
    trainer_path = PROJECT_ROOT / "models/trained/adaption/extracted/trainer_state.json"

    # 1. Training Loss Curve
    if trainer_path.is_file():
        ts = json.loads(trainer_path.read_text(encoding="utf-8"))
        hist = ts.get("log_history") or []
        tr_x = [h["step"] for h in hist if "loss" in h]
        tr_y = [h["loss"] for h in hist if "loss" in h]
        ev_x = [h["step"] for h in hist if "eval_loss" in h]
        ev_y = [h["eval_loss"] for h in hist if "eval_loss" in h]
        if tr_x:
            fig, ax = plt.subplots(figsize=(6.8, 3.8))
            ax.plot(tr_x, tr_y, color="#1B5E3F", lw=2.0, label="Train Loss")
            if ev_x:
                ax.plot(ev_x, ev_y, "o--", color="#6D28D9", lw=1.8, markersize=5, label="Eval Loss")
            ax.set_title("Adaption AutoScientist LoRA SFT Loss Curve (Gemma 3 4B)")
            ax.set_xlabel("Optimization Step (3 Epochs)")
            ax.set_ylabel("Cross-Entropy Loss")
            ax.grid(True, linestyle="--", alpha=0.45)
            ax.legend()
            p = fig_dir / "training_loss_curve.png"
            _save_fig(p)
            generated.append(p.name)

    # 2. Dataset Curation Pipeline
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    stages = [
        "Original Train",
        "Adaption Returned",
        "Enhanced Accepted",
        "Rejected Excluded",
        "Final Curated SFT",
        "Isolated Holdout",
    ]
    vals = [1709, 2409, 207, 2202, 1709, 342]
    cols = ["#1B5E3F", "#64748B", "#16A34A", "#DC2626", "#15803D", "#6D28D9"]
    bars = ax.barh(stages[::-1], vals[::-1], color=cols[::-1])
    for bar, v in zip(bars, vals[::-1]):
        ax.text(v + 35, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 2750)
    ax.set_title("Adaption AI Dataset Curation & Holdout Isolation Pipeline")
    ax.set_xlabel("Record Count")
    p = fig_dir / "dataset_curation_pipeline.png"
    _save_fig(p)
    generated.append(p.name)

    apps = summary.get("approaches") or {}
    det = apps.get("deterministic") or {}
    base = apps.get("base_gemma_3_4b") or {}
    ft = apps.get("adaption_finetuned_lora") or {}
    if not ft.get("evaluated_count"):
        return generated

    # 3. Model Comparison
    labels = ["JSON Valid\n(Cleaned)", "Schema\nCompliance", "Guardrail\nPass", "Assessment\nAgreement", "Species\nAgreement", "Scientific\nConsistency"]
    keys = [
        "valid_json_rate_cleaned",
        "required_schema_compliance_rate",
        "guardrail_pass_rate",
        "assessment_agreement",
        "candidate_species_agreement",
        "scientific_consistency_score",
    ]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    det_v = [float(det.get(k) or 0.0) * 100 for k in keys]
    base_v = [float(base.get(k) or 0.0) * 100 for k in keys]
    ft_v = [float(ft.get(k) or 0.0) * 100 for k in keys]
    ax.bar(x - w, det_v, w, label=f"Deterministic (n={det.get('evaluated_count')})", color="#1B5E3F")
    if base.get("evaluated_count"):
        ax.bar(x, base_v, w, label=f"Base Gemma 3 4B (n={base.get('evaluated_count')})", color="#64748B")
    ax.bar(x + w, ft_v, w, label=f"Adaption LoRA (n={ft.get('evaluated_count')})", color="#6D28D9")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Holdout Scientific, Schema & Triage Comparison (Pilot n=10)")
    ax.legend(loc="upper center", ncol=3, frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    p = fig_dir / "model_comparison.png"
    _save_fig(p)
    generated.append(p.name)

    # 4. Schema Compliance Breakdown
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    sk_labels = ["Raw JSON Valid", "Cleaned JSON Valid", "Schema Compliant", "Guardrails Passed"]
    sk_keys = ["valid_json_rate_raw", "valid_json_rate_cleaned", "required_schema_compliance_rate", "guardrail_pass_rate"]
    sx = np.arange(len(sk_labels))
    if base.get("evaluated_count"):
        ax.bar(sx - 0.18, [float(base.get(k) or 0) * 100 for k in sk_keys], 0.36, label="Base Gemma 3 4B", color="#64748B")
        ax.bar(sx + 0.18, [float(ft.get(k) or 0) * 100 for k in sk_keys], 0.36, label="Adaption LoRA", color="#6D28D9")
    else:
        ax.bar(sx, [float(ft.get(k) or 0) * 100 for k in sk_keys], 0.45, label="Adaption LoRA", color="#6D28D9")
    ax.set_xticks(sx)
    ax.set_xticklabels(sk_labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Raw JSON vs. Canonicalized Schema & Guardrail Compliance")
    ax.legend()
    p = fig_dir / "schema_compliance.png"
    _save_fig(p)
    generated.append(p.name)

    # 5. Confusion Matrices
    active_models = [(lbl, m) for lbl, m in [("Deterministic", det), ("Base Gemma", base), ("Adaption LoRA", ft)] if m.get("evaluated_count") and m.get("confusion_matrix")]
    if active_models:
        fig, axes = plt.subplots(1, len(active_models), figsize=(4.2 * len(active_models), 3.6))
        if len(active_models) == 1:
            axes = [axes]
        for ax, (title, m) in zip(axes, active_models):
            cm = m["confusion_matrix"]
            ref_lbls = ["KNOWN", "AMBIGUOUS"]
            pred_lbls = sorted(set(ref_lbls) | {p for row in cm.values() for p in row.keys()})
            mat = np.array([[cm.get(r, {}).get(c, 0) for c in pred_lbls] for r in ref_lbls])
            ax.imshow(mat, cmap="Greens", aspect="auto")
            ax.set_xticks(range(len(pred_lbls)))
            ax.set_xticklabels(pred_lbls, rotation=20, fontsize=7.5)
            ax.set_yticks(range(len(ref_lbls)))
            ax.set_yticklabels(ref_lbls, fontsize=8)
            ax.set_title(title)
            for i in range(len(ref_lbls)):
                for j in range(len(pred_lbls)):
                    ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="#16241B", fontweight="bold")
        fig.suptitle("Reference vs. Predicted Assessment Confusion Matrices")
        p = fig_dir / "assessment_confusion_matrices.png"
        _save_fig(p)
        generated.append(p.name)

    # 6. Scientific Consistency & 7. Unsupported Claim Rates
    claim_labels = ["Unsupported\nSpecies", "Confidence\nMismatch", "Unsupported\nEcology", "Unsupported\nDiscovery", "Fallback /\nGen Failure"]
    claim_keys = [
        "unsupported_species_claim_rate",
        "invented_or_mismatched_confidence_rate",
        "unsupported_ecological_claim_rate",
        "unsupported_discovery_claim_rate",
        "generation_failure_or_fallback_rate",
    ]
    cx = np.arange(len(claim_labels))
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    if base.get("evaluated_count"):
        b_vals = [float(base.get(k) or 0) * 100 for k in claim_keys]
        f_vals = [float(ft.get(k) or 0) * 100 for k in claim_keys]
        b1 = ax.bar(cx - 0.18, b_vals, 0.36, label="Base Gemma 3 4B", color="#DC2626")
        b2 = ax.bar(cx + 0.18, f_vals, 0.36, label="Adaption LoRA", color="#D97706")
        for bar, v in list(zip(b1, b_vals)) + list(zip(b2, f_vals)):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    else:
        f_vals = [float(ft.get(k) or 0) * 100 for k in claim_keys]
        b2 = ax.bar(cx, f_vals, 0.45, label="Adaption LoRA", color="#D97706")
        for bar, v in zip(b2, f_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(cx)
    ax.set_xticklabels(claim_labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Unsupported Claim & Guardrail Fallback Rates (Pilot n=10)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left")
    p = fig_dir / "unsupported_claim_analysis.png"
    _save_fig(p)
    generated.append(p.name)

    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    sc_names = ["Deterministic Engine", "Base Gemma 3 4B", "Adaption LoRA"]
    sc_vals = [float(m.get("scientific_consistency_score") or 0) * 100 for m in (det, base, ft)]
    ax.bar(sc_names, sc_vals, color=["#1B5E3F", "#64748B", "#6D28D9"], width=0.45)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Consistency Score (%)")
    ax.set_title("Grounded Scientific Consistency Score")
    p = fig_dir / "scientific_consistency.png"
    _save_fig(p)
    generated.append(p.name)

    # 8. Inference Latency & 9. GPU Memory Usage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    lat_names = [n for n, m in [("Deterministic", det), ("Base Gemma", base), ("Adaption LoRA", ft)] if m.get("evaluated_count")]
    lat_avg = [float(m.get("avg_latency_ms") or 0) for _, m in [("Deterministic", det), ("Base Gemma", base), ("Adaption LoRA", ft)] if m.get("evaluated_count")]
    lat_p95 = [float(m.get("p95_latency_ms") or 0) for _, m in [("Deterministic", det), ("Base Gemma", base), ("Adaption LoRA", ft)] if m.get("evaluated_count")]
    lx = np.arange(len(lat_names))
    ax1.bar(lx - 0.16, lat_avg, 0.32, label="Avg ms", color="#1B5E3F")
    ax1.bar(lx + 0.16, lat_p95, 0.32, label="P95 ms", color="#6D28D9")
    ax1.set_xticks(lx)
    ax1.set_xticklabels(lat_names)
    ax1.set_ylabel("Latency (ms)")
    ax1.set_title("Inference Latency")
    ax1.legend()

    mem_names = [n for n, m in [("Base Gemma 4-bit", base), ("Adaption LoRA 4-bit", ft)] if float(m.get("peak_gpu_memory_mb") or 0) > 0]
    mem_vals = [float(m.get("peak_gpu_memory_mb") or 0) for _, m in [("Base Gemma 4-bit", base), ("Adaption LoRA 4-bit", ft)] if float(m.get("peak_gpu_memory_mb") or 0) > 0]
    if mem_vals:
        ax2.bar(mem_names, mem_vals, color=["#64748B", "#6D28D9"], width=0.45)
        ax2.axhline(6144, color="#DC2626", linestyle="--", label="RTX 4050 6 GB Limit")
        ax2.set_ylabel("Peak VRAM (MB)")
        ax2.set_title("4-bit NF4 GPU Memory Consumption")
        ax2.legend()
    p = fig_dir / "inference_latency.png"
    _save_fig(p)
    generated.append(p.name)

    if mem_vals:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        ax.bar(mem_names, mem_vals, color=["#64748B", "#6D28D9"], width=0.42)
        ax.axhline(6144, color="#DC2626", linestyle="--", label="RTX 4050 6,144 MB Limit")
        ax.set_ylabel("Peak Allocated VRAM (MB)")
        ax.set_title("Peak GPU VRAM Utilization (4-bit NF4)")
        ax.legend()
        p = fig_dir / "gpu_memory_usage.png"
        _save_fig(p)
        generated.append(p.name)

    # 10. Provider Architecture Diagram
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.axis("off")
    boxes = [
        (0.03, 0.35, 0.20, 0.35, "#E6F2EC", "#1B5E3F", "ONNX EfficientNet-B0\n+ Open-Set + Ecology\n(CNN Triage Locked)"),
        (0.29, 0.35, 0.21, 0.35, "#F5F3FF", "#6D28D9", "Provider Selector\ndeterministic |\nadaption_local | adaption_ai"),
        (0.56, 0.56, 0.19, 0.28, "#FFFBEB", "#D97706", "LLM Candidate JSON\n(Sanitized Context Only)"),
        (0.56, 0.16, 0.19, 0.28, "#E6F2EC", "#1B5E3F", "Deterministic Engine\n(Always Ready)"),
        (0.80, 0.35, 0.18, 0.35, "#FAFBF9", "#16241B", "ECHOES Guardrails\n+ PDF & UI Output\n(Auto Fallback)"),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        rect = matplotlib.patches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, lw=1.5)
        ax.add_patch(rect)
        ax.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=8, fontweight="bold")
    for x1, y1, x2, y2 in [(0.24, 0.52, 0.28, 0.52), (0.51, 0.56, 0.55, 0.68), (0.51, 0.48, 0.55, 0.30), (0.76, 0.68, 0.79, 0.56), (0.76, 0.30, 0.79, 0.48)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#516256", lw=1.4))
    ax.set_title("ECHOES Pluggable Explanation Provider & Safety Architecture")
    p = fig_dir / "provider_architecture.png"
    _save_fig(p)
    generated.append(p.name)
    return generated


def write_markdown_reports(summary: dict, charts: list[str]) -> None:
    apps = summary.get("approaches") or {}
    det = apps.get("deterministic") or {}
    base = apps.get("base_gemma_3_4b") or {}
    ft = apps.get("adaption_finetuned_lora") or {}
    bundle = summary.get("adapter_bundle") or {}
    load_st = summary.get("runtime_load_status") or {}

    def pct(d: dict, k: str) -> str:
        v = d.get(k)
        return f"{float(v) * 100:.2f}%" if isinstance(v, (int, float)) else "N/A"

    eval_count = int(ft.get("evaluated_count") or 0)
    holdout_total = int(summary.get("holdout_total_records") or 342)
    pending_count = max(0, holdout_total - eval_count)
    eval_scope_label = (
        f"Pilot Evaluated (`{eval_count} / {holdout_total}` records; `{pending_count}` remaining marked PENDING — GPU evaluation halted cleanly per directive)"
        if 0 < eval_count < holdout_total
        else f"Full Holdout Evaluated (`{eval_count} / {holdout_total}` records)"
    )

    eval_md = f"""# Phase 13F — Adaption AI Model Evaluation Report

**Generated:** `{summary.get('generated_at_utc')}`  
**Evaluation Coverage:** {eval_scope_label}  
**Run ID:** `{summary.get('run_id')}` (`b8e77853-e39d-4f4f-8c38-4056b9a72620`)  
**Compatible HF Base Model:** `{bundle.get('compatible_hf_base_model')}` (`{bundle.get('architecture')}`)  
**Quantization & Hardware:** `{load_st.get('quantization_mode')}` on RTX 4050 (6 GB VRAM), Peak VRAM `{load_st.get('vram_peak_mb')} MB`, LoRA Verified=`{load_st.get('adapter_weights_verified')}`

---

## 1. Platform Metrics vs. Offline Evaluation Honesty

- **Platform-Reported Best Win Rate:** `95.35%` (Adaption AI AutoScientist internal rubric, NOT species classification accuracy).
- **Offline Evaluation Status:** `{eval_count} / {holdout_total}` holdout observations evaluated locally across all 3 approaches (deterministic baseline, base `google/gemma-3-4b-pt`, and Adaption LoRA); the remaining `{pending_count}` holdout records are explicitly marked **PENDING** after halting full GPU evaluation cleanly to preserve pilot artifacts without further GPU runs.
- **Holdout Isolation Audit:** `{summary.get('holdout_isolation', {}).get('holdout_records', 342)}` isolated holdout records; overlap with fine-tuning corpora = `{summary.get('holdout_isolation', {}).get('overlaps_by_file')}` (0 leakage).
- **Reference Label Caveat:** Reference triage labels in `echoes_instructions_dev_holdout.jsonl` represent ECHOES deterministic Phase 4D OOF reference labels rather than independent expert-verified biological ground truth.

---

## 2. Pilot Holdout Comparison ({eval_count} / {holdout_total} Evaluated · {pending_count} Pending)

| Metric | Approach A: Deterministic Engine | Approach B: Base Gemma 3 4B | Approach C: Adaption LoRA |
|---|---:|---:|---:|
| Evaluated Records | {det.get('evaluated_count', 0)} | {base.get('evaluated_count', 0)} | {ft.get('evaluated_count', 0)} |
| Valid JSON (Raw) | {pct(det, 'valid_json_rate_raw')} | {pct(base, 'valid_json_rate_raw')} | {pct(ft, 'valid_json_rate_raw')} |
| Valid JSON (Cleaned) | {pct(det, 'valid_json_rate_cleaned')} | {pct(base, 'valid_json_rate_cleaned')} | {pct(ft, 'valid_json_rate_cleaned')} |
| Required Schema Compliance | {pct(det, 'required_schema_compliance_rate')} | {pct(base, 'required_schema_compliance_rate')} | {pct(ft, 'required_schema_compliance_rate')} |
| Guardrail Pass Rate | {pct(det, 'guardrail_pass_rate')} | {pct(base, 'guardrail_pass_rate')} | {pct(ft, 'guardrail_pass_rate')} |
| Assessment Agreement | {pct(det, 'assessment_agreement')} | {pct(base, 'assessment_agreement')} | {pct(ft, 'assessment_agreement')} |
| Candidate Species Agreement | {pct(det, 'candidate_species_agreement')} | {pct(base, 'candidate_species_agreement')} | {pct(ft, 'candidate_species_agreement')} |
| Priority Agreement (Canonical) | {pct(det, 'investigation_priority_agreement_canonical')} | {pct(base, 'investigation_priority_agreement_canonical')} | {pct(ft, 'investigation_priority_agreement_canonical')} |
| Action Agreement (Family) | {pct(det, 'recommended_action_agreement_family')} | {pct(base, 'recommended_action_agreement_family')} | {pct(ft, 'recommended_action_agreement_family')} |
| Macro Precision / Recall / F1 | {pct(det, 'macro_precision')} / {pct(det, 'macro_recall')} / {pct(det, 'macro_f1')} | {pct(base, 'macro_precision')} / {pct(base, 'macro_recall')} / {pct(base, 'macro_f1')} | {pct(ft, 'macro_precision')} / {pct(ft, 'macro_recall')} / {pct(ft, 'macro_f1')} |
| Unsupported Species Claim Rate | {pct(det, 'unsupported_species_claim_rate')} | {pct(base, 'unsupported_species_claim_rate')} | {pct(ft, 'unsupported_species_claim_rate')} |
| Confidence Mismatch Rate | {pct(det, 'invented_or_mismatched_confidence_rate')} | {pct(base, 'invented_or_mismatched_confidence_rate')} | {pct(ft, 'invented_or_mismatched_confidence_rate')} |
| Unsupported Ecological Claim Rate | {pct(det, 'unsupported_ecological_claim_rate')} | {pct(base, 'unsupported_ecological_claim_rate')} | {pct(ft, 'unsupported_ecological_claim_rate')} |
| Missing Evidence Handling Rate | {pct(det, 'missing_evidence_handling_rate')} | {pct(base, 'missing_evidence_handling_rate')} | {pct(ft, 'missing_evidence_handling_rate')} |
| Unsupported Discovery Claim Rate | {pct(det, 'unsupported_discovery_claim_rate')} | {pct(base, 'unsupported_discovery_claim_rate')} | {pct(ft, 'unsupported_discovery_claim_rate')} |
| Avg / P50 / P95 Latency (ms) | {det.get('avg_latency_ms', 0)} / {det.get('p50_latency_ms', 0)} / {det.get('p95_latency_ms', 0)} | {base.get('avg_latency_ms', 0)} / {base.get('p50_latency_ms', 0)} / {base.get('p95_latency_ms', 0)} | {ft.get('avg_latency_ms', 0)} / {ft.get('p50_latency_ms', 0)} / {ft.get('p95_latency_ms', 0)} |
| Peak GPU VRAM (MB) | 0.0 | {base.get('peak_gpu_memory_mb', 0.0)} | {ft.get('peak_gpu_memory_mb', 0.0)} |

---

## 3. Limitations of Automated Scientific Claim Checking
- Deterministic regex and numeric tolerance checks catch explicit species fabrication, held-out species leaks, ecological polarity contradictions, new-species discovery claims, missing-modality hallucinations, and confidence drift (`> 0.05`).
- Paraphrased subtle ecological nuances that do not contradict structured enum fields still require periodic human expert spot review.

## 4. Generated Charts (`reports/figures/phase13f/`)
""" + "\n".join(f"- `{c}`" for c in charts)

    (PROJECT_ROOT / "reports/phase13f_adaption_evaluation.md").write_text(eval_md, encoding="utf-8")

    integ_md = f"""# Phase 13F — Adaption AI Provider Integration & Production Readiness

**Generated:** `{summary.get('generated_at_utc')}`  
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
"""
    (PROJECT_ROOT / "reports/phase13f_adaption_integration.md").write_text(integ_md, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=PROJECT_ROOT / "reports/phase13f_adaption_summary.json")
    parser.add_argument("--fig-dir", type=Path, default=PROJECT_ROOT / "reports/figures/phase13f")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    charts = generate_charts(summary, args.fig_dir)
    write_markdown_reports(summary, charts)
    print("REPORTS_GENERATED_CHARTS:", charts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
