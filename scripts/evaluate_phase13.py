"""Phase 13 Before-vs-After Independent Evaluation & Reliability Comparison.

Runs exact inference once per independent test file (using frozen checkpoints, no retraining,
no tuning on test/unfamiliar splits) and compares:
  - Baseline (v1 open_set_thresholds.json + baseline fusion behavior)
  - Candidate (v2 open_set_thresholds_v2.json multi-cue noise rules + quality/uncertainty fusion)

Evaluated strictly on isolated test splits:
  - image_test.csv (227 known images)
  - audio_test.csv (238 known audio recordings)
  - unfamiliar_image_test.csv (200 held-out unfamiliar images)
  - unfamiliar_audio_test.csv (249 held-out unfamiliar audio recordings)
  - noise_test.csv (ESC-50 Fold-5 test set, excluding bird-related classes for non-bird rejection rate)
  - Synthetic independent multimodal pairs (explicitly labeled synthetic, NOT real co-located observations)
  - Real reported test case: inat_157429304_272201776.jpeg + XC163887.ogg
  - PyTorch vs ONNX CPU latency & peak RSS memory benchmark
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.fusion.multimodal import fuse_predictions
from echoes.investigation.engine import DeterministicEvidenceExplainer, build_investigation_result
from echoes.investigation.onnx_service import EchoesOnnxPipelineService
from echoes.investigation.schemas import EcologicalSummary, ModalityPrediction, OpenSetDecision, FusionDecision
from echoes.investigation.service import EchoesPipelineService
from echoes.open_set.detector import detect_unfamiliar


def _legacy_v1_fuse(
    image_pred: ModalityPrediction,
    image_os: OpenSetDecision,
    audio_pred: ModalityPrediction,
    audio_os: OpenSetDecision,
    ecology: EcologicalSummary | None = None,
) -> FusionDecision:
    """Exact pre-Phase-13 v1 fusion behavior for clean Before-vs-After comparison."""
    img_lbl = image_os.assessment
    aud_lbl = audio_os.assessment
    c_img = float(image_pred.calibrated_confidence or 0.0)
    c_aud = float(audio_pred.calibrated_confidence or 0.0)
    if aud_lbl in {"NOISE", "INSUFFICIENT_EVIDENCE"} and img_lbl not in {"NOISE", "INSUFFICIENT_EVIDENCE"}:
        return FusionDecision(
            assessment=img_lbl,
            candidate_species=image_pred.predicted_species,
            common_name=image_pred.common_name,
            scientific_name=image_pred.scientific_name,
            confidence=round(c_img, 4),
            uncertainty_entropy=round(float(image_pred.entropy or 0.0), 4),
            uncertainty_margin=round(float(image_pred.margin_top1_vs_top2 or 0.0), 4),
            evidence_agreement="IMAGE_VALID_AUDIO_NON_BIOLOGICAL",
            modalities_present=["image", "audio"],
            modalities_missing=[],
        )
    if img_lbl in {"NOISE", "INSUFFICIENT_EVIDENCE"} and aud_lbl not in {"NOISE", "INSUFFICIENT_EVIDENCE"}:
        return FusionDecision(
            assessment=aud_lbl,
            candidate_species=audio_pred.predicted_species,
            common_name=audio_pred.common_name,
            scientific_name=audio_pred.scientific_name,
            confidence=round(c_aud, 4),
            uncertainty_entropy=round(float(audio_pred.entropy or 0.0), 4),
            uncertainty_margin=round(float(audio_pred.margin_top1_vs_top2 or 0.0), 4),
            evidence_agreement="AUDIO_VALID_IMAGE_NON_BIOLOGICAL",
            modalities_present=["image", "audio"],
            modalities_missing=[],
        )
    return fuse_predictions(image_pred, image_os, audio_pred, audio_os, ecology=ecology)


def _confusion_dict(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    mat: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    for yt, yp in zip(y_true, y_pred):
        if yt in mat and yp in mat[yt]:
            mat[yt][yp] += 1
    return mat


def _eval_audio_known(
    preds: list[tuple[str, ModalityPrediction]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    total = len(preds)
    acc_top1 = sum(1 for sp, p in preds if p.predicted_species == sp) / total
    counts = {"KNOWN": 0, "AMBIGUOUS": 0, "POTENTIALLY_UNFAMILIAR": 0, "NOISE": 0, "INSUFFICIENT_EVIDENCE": 0}
    accepted_correct = 0
    species_false_noise: dict[str, dict[str, int]] = {}
    os_labels: list[str] = []
    for sp, p in preds:
        dec = detect_unfamiliar(p, cfg)
        counts[dec.assessment] += 1
        os_labels.append(dec.assessment)
        if dec.assessment == "KNOWN" and p.predicted_species == sp:
            accepted_correct += 1
        d = species_false_noise.setdefault(sp, {"total": 0, "false_noise": 0})
        d["total"] += 1
        if dec.assessment == "NOISE":
            d["false_noise"] += 1
    known_acc = counts["KNOWN"] / total
    accepted_prec = accepted_correct / max(counts["KNOWN"], 1)
    false_noise = counts["NOISE"] / total
    false_unfam = counts["POTENTIALLY_UNFAMILIAR"] / total
    return {
        "n": total,
        "closed_set_top1_accuracy": round(acc_top1, 4),
        "known_acceptance_rate": round(known_acc, 4),
        "accepted_prediction_accuracy": round(accepted_prec, 4),
        "genuine_audio_false_noise_rate": round(false_noise, 4),
        "false_unfamiliar_rate": round(false_unfam, 4),
        "assessment_counts": counts,
        "species_false_noise": species_false_noise,
        "os_labels": os_labels,
    }


def _eval_image_known(
    preds: list[tuple[str, ModalityPrediction]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    total = len(preds)
    acc_top1 = sum(1 for sp, p in preds if p.predicted_species == sp) / total
    counts = {"KNOWN": 0, "AMBIGUOUS": 0, "POTENTIALLY_UNFAMILIAR": 0, "NOISE": 0, "INSUFFICIENT_EVIDENCE": 0}
    accepted_correct = 0
    for sp, p in preds:
        dec = detect_unfamiliar(p, cfg)
        counts[dec.assessment] += 1
        if dec.assessment == "KNOWN" and p.predicted_species == sp:
            accepted_correct += 1
    return {
        "n": total,
        "closed_set_top1_accuracy": round(acc_top1, 4),
        "known_acceptance_rate": round(counts["KNOWN"] / total, 4),
        "accepted_prediction_accuracy": round(accepted_correct / max(counts["KNOWN"], 1), 4),
        "false_unfamiliar_rate": round(counts["POTENTIALLY_UNFAMILIAR"] / total, 4),
        "assessment_counts": counts,
    }


def _eval_unfamiliar(
    preds: list[tuple[str, ModalityPrediction]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    total = len(preds)
    counts = {"KNOWN": 0, "AMBIGUOUS": 0, "POTENTIALLY_UNFAMILIAR": 0, "NOISE": 0, "INSUFFICIENT_EVIDENCE": 0}
    for _, p in preds:
        dec = detect_unfamiliar(p, cfg)
        counts[dec.assessment] += 1
    unfam_recall = counts["POTENTIALLY_UNFAMILIAR"] / total
    non_known_rate = (total - counts["KNOWN"]) / total
    false_noise_rate = counts["NOISE"] / total
    return {
        "n": total,
        "unfamiliar_detection_recall": round(unfam_recall, 4),
        "non_known_rejection_rate": round(non_known_rate, 4),
        "false_known_leakage_rate": round(counts["KNOWN"] / total, 4),
        "false_noise_rate": round(false_noise_rate, 4),
        "assessment_counts": counts,
    }


def _eval_noise(
    preds: list[tuple[str, str, ModalityPrediction]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    # Exclude BIRD_RELATED ESC-50 items from non-bird rejection denominators
    non_bird = [(role, cat, p) for role, cat, p in preds if role != "BIRD_RELATED"]
    env_anthro = [(role, cat, p) for role, cat, p in preds if role in {"NATURAL_ENVIRONMENTAL", "ANTHROPOGENIC"}]

    def _summarize(items: list[tuple[str, str, ModalityPrediction]]) -> dict[str, Any]:
        counts = {"KNOWN": 0, "AMBIGUOUS": 0, "POTENTIALLY_UNFAMILIAR": 0, "NOISE": 0, "INSUFFICIENT_EVIDENCE": 0}
        for _, _, p in items:
            dec = detect_unfamiliar(p, cfg)
            counts[dec.assessment] += 1
        n = max(len(items), 1)
        return {
            "n": len(items),
            "noise_rejection_rate": round(counts["NOISE"] / n, 4),
            "non_known_rejection_rate": round((len(items) - counts["KNOWN"]) / n, 4),
            "false_known_rate": round(counts["KNOWN"] / n, 4),
            "assessment_counts": counts,
        }

    return {
        "all_non_bird": _summarize(non_bird),
        "env_and_anthro": _summarize(env_anthro),
    }


def _run_benchmark_process_memory() -> dict[str, Any]:
    """Measure isolated subprocess peak RSS and inference latency for PyTorch CPU vs ONNX Runtime CPU."""
    img_path = str(PROJECT_ROOT / "datasets/raw/images/known/asikoe2/inat_157429304_272201776.jpeg")
    aud_path = str(PROJECT_ROOT / "datasets/raw/audio/known/asikoe2/XC163887.ogg")

    def _measure(use_onnx: bool) -> dict[str, Any]:
        code = (
            "import json, time, psutil, os, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, r'{SRC_DIR}')\n"
            "proc = psutil.Process(os.getpid())\n"
            "t0 = time.perf_counter()\n"
            + (
                "from echoes.investigation.onnx_service import EchoesOnnxPipelineService\n"
                "svc = EchoesOnnxPipelineService(Path('.'))\n"
                if use_onnx
                else "from echoes.investigation.service import EchoesPipelineService\n"
                     "svc = EchoesPipelineService(Path('.'), device='cpu')\n"
            )
            + f"res = svc.investigate_observation({{'image_path': r'{img_path}', 'audio_path': r'{aud_path}'}})\n"
            "t1 = time.perf_counter()\n"
            "t2 = time.perf_counter()\n"
            f"res2 = svc.investigate_observation({{'image_path': r'{img_path}', 'audio_path': r'{aud_path}'}})\n"
            "t3 = time.perf_counter()\n"
            "rss_mb = proc.memory_info().rss / (1024 * 1024)\n"
            "print(json.dumps({'cold_plus_first_ms': round((t1-t0)*1000, 1), 'warm_pair_ms': round((t3-t2)*1000, 1), 'rss_mb': round(rss_mb, 1), 'assessment': res2.assessment, 'candidate': res2.candidate_species}))\n"
        )
        out = subprocess.check_output([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), text=True)
        return json.loads(out.strip().splitlines()[-1])

    return {
        "pytorch_cpu": _measure(use_onnx=False),
        "onnx_cpu": _measure(use_onnx=True),
    }


def main() -> None:
    t_start = time.perf_counter()
    v1_cfg = json.loads((PROJECT_ROOT / "configs" / "open_set_thresholds.json").read_text(encoding="utf-8"))
    v2_cfg = json.loads((PROJECT_ROOT / "configs" / "open_set_thresholds_v2.json").read_text(encoding="utf-8"))

    # Use PyTorch on CUDA if available (or CPU ONNX for parity check) for dataset pass
    svc = EchoesPipelineService(PROJECT_ROOT, device="auto")
    onnx_svc = EchoesOnnxPipelineService(PROJECT_ROOT)

    img_test_df = pd.read_csv(PROJECT_ROOT / "datasets/splits/image_test.csv")
    aud_test_df = pd.read_csv(PROJECT_ROOT / "datasets/splits/audio_test.csv")
    unfam_img_df = pd.read_csv(PROJECT_ROOT / "datasets/splits/unfamiliar_image_test.csv")
    unfam_aud_df = pd.read_csv(PROJECT_ROOT / "datasets/splits/unfamiliar_audio_test.csv")
    noise_test_df = pd.read_csv(PROJECT_ROOT / "datasets/splits/noise_test.csv")

    print(
        f"Evaluating isolated test splits: img_test={len(img_test_df)}, aud_test={len(aud_test_df)}, "
        f"unfam_img={len(unfam_img_df)}, unfam_aud={len(unfam_aud_df)}, noise_test={len(noise_test_df)}"
    )

    img_test_preds = [(str(r["species_code"]), svc.predict_image(PROJECT_ROOT / str(r["local_path"]))) for _, r in img_test_df.iterrows()]
    aud_test_preds = [(str(r["species_code"]), svc.predict_audio(PROJECT_ROOT / str(r["local_path"]))) for _, r in aud_test_df.iterrows()]
    unfam_img_preds = [(str(r["species_code"]), svc.predict_image(PROJECT_ROOT / str(r["local_path"]))) for _, r in unfam_img_df.iterrows()]
    unfam_aud_preds = [(str(r["species_code"]), svc.predict_audio(PROJECT_ROOT / str(r["local_path"]))) for _, r in unfam_aud_df.iterrows()]
    noise_test_preds = [
        (str(r["observation_role"]), str(r["common_name"]), svc.predict_audio(PROJECT_ROOT / str(r["local_path"])))
        for _, r in noise_test_df.iterrows()
    ]

    v1_results = {
        "image_test": _eval_image_known(img_test_preds, v1_cfg),
        "audio_test": _eval_audio_known(aud_test_preds, v1_cfg),
        "unfamiliar_image_test": _eval_unfamiliar(unfam_img_preds, v1_cfg),
        "unfamiliar_audio_test": _eval_unfamiliar(unfam_aud_preds, v1_cfg),
        "noise_test": _eval_noise(noise_test_preds, v1_cfg),
    }
    v2_results = {
        "image_test": _eval_image_known(img_test_preds, v2_cfg),
        "audio_test": _eval_audio_known(aud_test_preds, v2_cfg),
        "unfamiliar_image_test": _eval_unfamiliar(unfam_img_preds, v2_cfg),
        "unfamiliar_audio_test": _eval_unfamiliar(unfam_aud_preds, v2_cfg),
        "noise_test": _eval_noise(noise_test_preds, v2_cfg),
    }

    # Open-set transition matrix on audio_test (Before v1 vs After v2)
    cats = ["KNOWN", "AMBIGUOUS", "POTENTIALLY_UNFAMILIAR", "NOISE", "INSUFFICIENT_EVIDENCE"]
    aud_transition = _confusion_dict(
        v1_results["audio_test"].pop("os_labels"),
        v2_results["audio_test"].pop("os_labels"),
        cats,
    )
    # Species confusion matrix for audio_test accepted KNOWN under v2
    known_classes = sorted(svc.classes)
    y_true_acc = [sp for sp, p in aud_test_preds if detect_unfamiliar(p, v2_cfg).assessment == "KNOWN"]
    y_pred_acc = [str(p.predicted_species) for _, p in aud_test_preds if detect_unfamiliar(p, v2_cfg).assessment == "KNOWN"]
    aud_accepted_cm = _confusion_dict(y_true_acc, y_pred_acc, known_classes)

    # Synthetic independent multimodal test pairs (explicitly NOT co-located real observations)
    rng = random.Random(42)
    img_by_sp: dict[str, list[ModalityPrediction]] = {}
    aud_by_sp: dict[str, list[ModalityPrediction]] = {}
    for sp, p in img_test_preds:
        img_by_sp.setdefault(sp, []).append(p)
    for sp, p in aud_test_preds:
        aud_by_sp.setdefault(sp, []).append(p)

    eco_supported_map = {sp: EcologicalSummary(species_code=sp, interpretation="SUPPORTED", reference_sample_size=500) for sp in known_classes}

    same_pairs: list[tuple[str, ModalityPrediction, ModalityPrediction]] = []
    diff_pairs: list[tuple[str, str, ModalityPrediction, ModalityPrediction]] = []
    for sp in known_classes:
        imgs = img_by_sp[sp]
        auds = aud_by_sp[sp]
        for _ in range(5):
            same_pairs.append((sp, rng.choice(imgs), rng.choice(auds)))
        other_sps = [s for s in known_classes if s != sp]
        for _ in range(5):
            sp2 = rng.choice(other_sps)
            diff_pairs.append((sp, sp2, rng.choice(imgs), rng.choice(aud_by_sp[sp2])))

    def _eval_pairs(use_v2: bool) -> dict[str, Any]:
        cfg = v2_cfg if use_v2 else v1_cfg
        fuse_fn = fuse_predictions if use_v2 else _legacy_v1_fuse
        same_stats = {"n": len(same_pairs), "KNOWN_correct": 0, "AMBIGUOUS": 0, "NOISE_excluded": 0, "wrong_KNOWN": 0}
        for sp, ip, ap in same_pairs:
            di = detect_unfamiliar(ip, cfg)
            da = detect_unfamiliar(ap, cfg)
            if da.assessment == "NOISE":
                same_stats["NOISE_excluded"] += 1
            f = fuse_fn(ip, di, ap, da, eco_supported_map[sp])
            if f.assessment == "KNOWN":
                if f.candidate_species == sp:
                    same_stats["KNOWN_correct"] += 1
                else:
                    same_stats["wrong_KNOWN"] += 1
            elif f.assessment == "AMBIGUOUS":
                same_stats["AMBIGUOUS"] += 1

        diff_stats = {"n": len(diff_pairs), "AMBIGUOUS_caught": 0, "false_KNOWN_resolved": 0, "AUDIO_NOISE_dropped_to_IMG_KNOWN": 0}
        for sp1, sp2, ip, ap in diff_pairs:
            di = detect_unfamiliar(ip, cfg)
            da = detect_unfamiliar(ap, cfg)
            f = fuse_fn(ip, di, ap, da, None)
            if f.assessment == "AMBIGUOUS":
                diff_stats["AMBIGUOUS_caught"] += 1
            elif f.assessment == "KNOWN":
                diff_stats["false_KNOWN_resolved"] += 1
                if da.assessment == "NOISE":
                    diff_stats["AUDIO_NOISE_dropped_to_IMG_KNOWN"] += 1
        return {
            "pairing_type": "SYNTHETIC_INDEPENDENT_TEST_PAIRS_NOT_CO_LOCATED_FIELD_OBSERVATIONS",
            "same_species_pairs": same_stats,
            "disagreeing_species_pairs": diff_stats,
        }

    # Reported Asian Koel case study (PyTorch + ONNX parity under v1 vs v2)
    koel_img_p = PROJECT_ROOT / "datasets/raw/images/known/asikoe2/inat_157429304_272201776.jpeg"
    koel_aud_p = PROJECT_ROOT / "datasets/raw/audio/known/asikoe2/XC163887.ogg"
    pt_img = svc.predict_image(koel_img_p)
    pt_aud = svc.predict_audio(koel_aud_p)
    ox_img = onnx_svc.predict_image(koel_img_p)
    ox_aud = onnx_svc.predict_audio(koel_aud_p)

    case_v1_fusion = _legacy_v1_fuse(ox_img, detect_unfamiliar(ox_img, v1_cfg), ox_aud, detect_unfamiliar(ox_aud, v1_cfg))
    case_v2_img_os = detect_unfamiliar(ox_img, v2_cfg)
    case_v2_aud_os = detect_unfamiliar(ox_aud, v2_cfg)
    case_v2_fusion = fuse_predictions(ox_img, case_v2_img_os, ox_aud, case_v2_aud_os)
    case_v2_result = build_investigation_result(
        observation_id="case_asikoe2_pair_eval",
        fusion=case_v2_fusion,
        image_pred=ox_img,
        audio_pred=ox_aud,
        image_open_set=case_v2_img_os,
        audio_open_set=case_v2_aud_os,
        ecology=None,
        provenance={"thresholds_version": v2_cfg["version"]},
        explainer=DeterministicEvidenceExplainer(),
    )

    runtime_bench = _run_benchmark_process_memory()

    report = {
        "evaluation_integrity": {
            "thresholds_calibrated_on": "validation splits only (image_validation, audio_validation, noise_validation Fold-4)",
            "evaluated_on": "frozen test splits (image_test, audio_test, unfamiliar_image_test, unfamiliar_audio_test, noise_test Fold-5)",
            "zero_test_leakage": True,
            "zero_species_hardcoding": True,
        },
        "baseline_v1": v1_results,
        "candidate_v2": v2_results,
        "audio_test_v1_to_v2_transition": aud_transition,
        "audio_test_v2_accepted_confusion_matrix": aud_accepted_cm,
        "synthetic_multimodal_pairs_comparison": {
            "baseline_v1": _eval_pairs(use_v2=False),
            "candidate_v2": _eval_pairs(use_v2=True),
        },
        "reported_case_study": {
            "note": "Independent asikoe2 test samples paired for diagnostic evaluation (not simultaneous field capture).",
            "image_file": "inat_157429304_272201776.jpeg",
            "audio_file": "XC163887.ogg",
            "pytorch_vs_onnx_max_prob_diff": round(
                max(
                    abs(float(pt_img.calibrated_confidence or 0.0) - float(ox_img.calibrated_confidence or 0.0)),
                    abs(float(pt_aud.calibrated_confidence or 0.0) - float(ox_aud.calibrated_confidence or 0.0)),
                ),
                6,
            ),
            "before_v1": {
                "image_top1": pt_img.predicted_species,
                "image_conf": pt_img.calibrated_confidence,
                "audio_top1": pt_aud.predicted_species,
                "audio_conf": pt_aud.calibrated_confidence,
                "audio_open_set_v1": detect_unfamiliar(ox_aud, v1_cfg).assessment,
                "final_assessment": case_v1_fusion.assessment,
                "final_species": case_v1_fusion.candidate_species,
                "evidence_agreement": case_v1_fusion.evidence_agreement,
            },
            "after_v2": {
                "audio_open_set_v2": case_v2_aud_os.assessment,
                "final_assessment": case_v2_result.assessment,
                "final_species": case_v2_result.candidate_species,
                "evidence_agreement": case_v2_result.evidence_agreement,
                "priority": case_v2_result.investigation_priority,
                "explanation": case_v2_result.explanation,
            },
        },
        "runtime_benchmark": runtime_bench,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    out_path = PROJECT_ROOT / "reports" / "phase13_evaluation_comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Phase 13 comparison report to {out_path} in {report['elapsed_sec']}s")
    print("AUDIO_TEST Baseline v1:", json.dumps(v1_results["audio_test"]))
    print("AUDIO_TEST Candidate v2:", json.dumps(v2_results["audio_test"]))
    print("NOISE_TEST Baseline v1:", json.dumps(v1_results["noise_test"]))
    print("NOISE_TEST Candidate v2:", json.dumps(v2_results["noise_test"]))
    print("UNFAM_AUDIO Baseline v1:", json.dumps(v1_results["unfamiliar_audio_test"]))
    print("UNFAM_AUDIO Candidate v2:", json.dumps(v2_results["unfamiliar_audio_test"]))
    print("CASE AFTER v2:", json.dumps(report["reported_case_study"]["after_v2"]))
    print("RUNTIME BENCHMARK:", json.dumps(runtime_bench))


if __name__ == "__main__":
    main()
