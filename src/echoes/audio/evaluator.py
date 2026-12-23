"""Recording-level validation evaluation, subgroup quality checks, and ECE calibration for audio."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch

from echoes.audio.dataset import (
    EchoesAudioBagDataset,
    create_audio_dataloader,
    load_audio_normalization_stats,
)
from echoes.audio.model import EfficientNetB0AudioMIL
from echoes.vision.evaluator import compute_expected_calibration_error


def evaluate_audio_validation(
    project_root: Path,
    model_dir: Path,
    val_manifest: Path | None = None,
    segments_manifest: Path | None = None,
    norm_stats_path: Path | None = None,
    qa_csv: Path | None = None,
    reports_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate best_model.pt at recording level strictly on audio_validation.csv."""
    model_dir = Path(model_dir)
    reports_dir = Path(reports_dir) if reports_dir is not None else (project_root / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    species_to_idx = mapping["species_to_idx"]
    idx_to_species = {int(k): v for k, v in mapping["idx_to_species"].items()}
    class_names = [idx_to_species[i] for i in range(mapping["num_classes"])]

    norm_path = norm_stats_path or (project_root / "datasets" / "processed" / "audio_normalization_stats.json")
    norm_mean, norm_std, prep_cfg = load_audio_normalization_stats(norm_path)

    val_csv = val_manifest or (project_root / "datasets" / "splits" / "audio_validation.csv")
    seg_csv = segments_manifest or (project_root / "datasets" / "splits" / "audio_segments_manifest.csv")
    audio_qa_csv = qa_csv or (reports_dir / "audio_quality_assessment.csv")
    mel_cache = cache_dir if cache_dir is not None else (project_root / "datasets" / "interim" / "audio_mel_cache")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False)
    mcfg = ckpt.get("model_config") or {}

    model = EfficientNetB0AudioMIL(
        num_classes=mapping["num_classes"],
        dropout_rate=float(mcfg.get("dropout_rate", 0.3)),
        pretrained=False,
        mil_pooling=str(mcfg.get("mil_pooling", "topk_mean")),
        topk_fraction=float(mcfg.get("topk_fraction", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = EchoesAudioBagDataset(
        recording_manifest_or_df=val_csv,
        segments_manifest_or_df=seg_csv,
        project_root=project_root,
        species_to_idx=species_to_idx,
        norm_mean=norm_mean,
        norm_std=norm_std,
        preprocess_cfg=prep_cfg,
        expected_split="VALIDATION",
        max_segments_per_bag=None,  # Evaluate all usable segments of each validation recording
        training_mode=False,
        cache_dir=mel_cache,
    )
    val_loader = create_audio_dataloader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    qa_lookup: dict[str, dict[str, Any]] = {}
    if audio_qa_csv.is_file():
        qa_df = pd.read_csv(audio_qa_csv, low_memory=False)
        qa_lookup = qa_df.set_index("observation_id").to_dict(orient="index")

    rec_probs_list: list[np.ndarray] = []
    rec_targets: list[int] = []
    rec_obs_ids: list[str] = []
    pred_rows: list[dict[str, Any]] = []
    seg_pred_rows: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        for rec_i, batch in enumerate(val_loader):
            bags = batch["bags"].to(device, non_blocking=True)
            bag_mask = batch["bag_mask"].to(device, non_blocking=True)
            target = int(batch["labels"][0].item())
            oid = batch["observation_ids"][0]
            seg_metas = batch["segment_metas"][0]

            rec_prob_t, seg_prob_t, _ = model.predict_recording_probabilities(bags, bag_mask=bag_mask)
            rec_prob = rec_prob_t.cpu().numpy()[0]
            seg_probs = seg_prob_t.cpu().numpy()[0]  # [K, C]

            rec_probs_list.append(rec_prob)
            rec_targets.append(target)
            rec_obs_ids.append(oid)

            pred_idx = int(np.argmax(rec_prob))
            true_sp = idx_to_species[target]
            pred_sp = idx_to_species[pred_idx]
            sorted_idxs = np.argsort(-rec_prob)
            top3 = [
                {"species_code": idx_to_species[int(j)], "probability": round(float(rec_prob[j]), 5)}
                for j in sorted_idxs[:3]
            ]
            entropy = float(-np.sum(rec_prob * np.log(np.maximum(rec_prob, 1e-12))))
            margin = float(rec_prob[sorted_idxs[0]] - rec_prob[sorted_idxs[1]]) if len(sorted_idxs) > 1 else 1.0

            seg_argmax = seg_probs.argmax(axis=1)
            seg_disagreement = float(1.0 - np.mean(seg_argmax == pred_idx)) if len(seg_argmax) > 0 else 0.0

            row_raw = val_ds.rec_df.iloc[rec_i]
            qa = qa_lookup.get(oid, {})
            qflags = str(qa.get("quality_flags") or row_raw.get("quality_flags") or "CLEAN")
            sec_labels = "" if pd.isna(qa.get("secondary_labels")) else str(qa.get("secondary_labels") or "")

            pred_rows.append(
                {
                    "observation_id": oid,
                    "source_identifier": row_raw.get("source_identifier"),
                    "local_path": row_raw["local_path"],
                    "ground_truth_species": true_sp,
                    "predicted_species": pred_sp,
                    "correct": bool(pred_idx == target),
                    "confidence": round(float(rec_prob[pred_idx]), 5),
                    "top3_hit": bool(target in sorted_idxs[:3]),
                    "top1_species": top3[0]["species_code"],
                    "top1_prob": top3[0]["probability"],
                    "top2_species": top3[1]["species_code"] if len(top3) > 1 else "",
                    "top2_prob": top3[1]["probability"] if len(top3) > 1 else 0.0,
                    "top3_species": top3[2]["species_code"] if len(top3) > 2 else "",
                    "top3_prob": top3[2]["probability"] if len(top3) > 2 else 0.0,
                    "prediction_entropy": round(entropy, 5),
                    "confidence_margin": round(margin, 5),
                    "segments_evaluated": int(len(seg_metas)),
                    "segment_disagreement_score": round(seg_disagreement, 4),
                    "duration_sec": qa.get("duration_sec", row_raw.get("duration_sec")),
                    "silence_pct": qa.get("silence_pct"),
                    "clipping_pct": qa.get("clipping_pct"),
                    "quality_rating": row_raw.get("quality_rating"),
                    "secondary_labels": sec_labels,
                    "quality_flags": qflags,
                    "probability_distribution_json": json.dumps(
                        {idx_to_species[k]: round(float(rec_prob[k]), 5) for k in range(len(class_names))}
                    ),
                }
            )

            for s_idx, sm in enumerate(seg_metas):
                sp_hat = idx_to_species[int(seg_argmax[s_idx])]
                seg_pred_rows.append(
                    {
                        "parent_observation_id": oid,
                        "segment_index": int(sm["segment_index"]),
                        "start_time_sec": sm["start_time_sec"],
                        "end_time_sec": sm["end_time_sec"],
                        "parent_ground_truth_species": true_sp,
                        "parent_predicted_species": pred_sp,
                        "segment_predicted_species": sp_hat,
                        "segment_top_prob": round(float(seg_probs[s_idx].max()), 5),
                        "segment_true_species_prob": round(float(seg_probs[s_idx, target]), 5),
                        "segment_rms": sm["segment_rms"],
                        "is_silent_segment": sm["is_silent_segment"],
                    }
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_infer_sec = time.perf_counter() - t0

    probs_mat = np.vstack(rec_probs_list)
    y_true = np.array(rec_targets, dtype=np.int64)
    y_pred = probs_mat.argmax(axis=1)
    top3_acc = float(np.mean([y_true[i] in np.argsort(-probs_mat[i])[:3] for i in range(len(y_true))]))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    ece, ece_bins = compute_expected_calibration_error(probs_mat, y_true, n_bins=10)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True))

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    per_species_rows = [
        {
            "species_code": class_names[i],
            "common_name": mapping["species_metadata"][class_names[i]]["common_name"],
            "scientific_name": mapping["species_metadata"][class_names[i]]["scientific_name"],
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1_score": round(float(per_f1[i]), 4),
            "support": int(per_sup[i]),
        }
        for i in range(len(class_names))
    ]
    pd.DataFrame(per_species_rows).to_csv(reports_dir / "audio_classification_report.csv", index=False)

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(reports_dir / "audio_validation_predictions.csv", index=False)
    seg_pred_df = pd.DataFrame(seg_pred_rows)
    seg_pred_df.to_csv(reports_dir / "audio_validation_segments_predictions.csv", index=False)

    # Weak-label segment agreement (explicitly labeled as non-ground-truth segment agreement)
    seg_weak_acc = float(
        (seg_pred_df["segment_predicted_species"] == seg_pred_df["parent_ground_truth_species"]).mean()
    ) if not seg_pred_df.empty else 0.0

    # Subgroup diagnostics
    def _subgroup(mask: pd.Series) -> dict[str, Any]:
        sub = pred_df[mask]
        n = int(len(sub))
        if n == 0:
            return {"sample_count": 0, "accuracy": None, "mean_confidence": None}
        return {
            "sample_count": n,
            "accuracy": round(float(sub["correct"].mean()), 4),
            "mean_confidence": round(float(sub["confidence"].mean()), 4),
            "sufficient_sample": n >= 5,
        }

    qflags_s = pred_df["quality_flags"].fillna("")
    subgroups = {
        "clean": _subgroup(qflags_s == "CLEAN"),
        "high_silence_gt_50pct": _subgroup(qflags_s.str.contains("HIGH_SILENCE_GT_50PCT|IS_EMPTY_OR_NEAR_SILENT")),
        "clipping_detected": _subgroup(qflags_s.str.contains("CLIPPING_DETECTED")),
        "short_lt_5s": _subgroup(qflags_s.str.contains("SHORT_DURATION_LT_5S|VERY_SHORT_LT_2S")),
        "multiple_annotated_species": _subgroup(pred_df["secondary_labels"].fillna("").astype(str).str.strip() != ""),
        "low_rating_lt_3": _subgroup(pd.to_numeric(pred_df["quality_rating"], errors="coerce") < 3.0),
    }

    confused_pairs: list[dict[str, Any]] = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {"true_species": class_names[i], "predicted_species": class_names[j], "count": int(cm[i, j])}
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    metrics_payload = {
        "evaluation_split": "VALIDATION_ONLY",
        "best_epoch": int(ckpt.get("epoch", 0)),
        "recording_count": int(len(y_true)),
        "segments_evaluated_total": int(len(seg_pred_df)),
        "recording_accuracy": round(acc, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "macro_precision": round(float(macro_p), 5),
        "macro_recall": round(float(macro_r), 5),
        "macro_f1": round(float(macro_f1), 5),
        "weighted_f1": round(float(weighted_f1), 5),
        "top3_accuracy": round(top3_acc, 5),
        "expected_calibration_error": ece,
        "ece_bins": ece_bins,
        "inference_latency_total_sec": round(float(total_infer_sec), 4),
        "inference_latency_ms_per_recording": round(1000.0 * float(total_infer_sec) / max(1, len(y_true)), 3),
        "weak_label_segment_match_rate_informational_only": round(seg_weak_acc, 5),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "normalized_confusion_matrix": np.round(cm_norm, 4).tolist(),
        "per_species": per_species_rows,
        "top_confused_pairs": confused_pairs[:10],
        "incorrect_high_confidence_count": int(((~pred_df["correct"]) & (pred_df["confidence"] >= 0.70)).sum()),
        "low_confidence_correct_count": int(((pred_df["correct"]) & (pred_df["confidence"] < 0.50)).sum()),
        "subgroups": subgroups,
    }
    (model_dir / "validation_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# ECHOES Phase 4B — Audio Baseline Validation Report",
        "",
        f"**Model:** EfficientNet-B0 1-Channel Log-Mel MIL (`{mcfg.get('mil_pooling', 'topk_mean')}`)",
        f"**Evaluation Split:** `VALIDATION` ONLY (`n = {len(y_true)}` recordings, `{len(seg_pred_df)}` non-silent/fallback segments)",
        f"**Best Checkpoint Epoch:** {metrics_payload['best_epoch']}",
        "",
        "## Recording-Level Validation Metrics",
        f"- **Recording Accuracy:** {metrics_payload['recording_accuracy']:.4f}",
        f"- **Balanced Accuracy:** {metrics_payload['balanced_accuracy']:.4f}",
        f"- **Macro F1:** {metrics_payload['macro_f1']:.4f}",
        f"- **Weighted F1:** {metrics_payload['weighted_f1']:.4f}",
        f"- **Top-3 Accuracy:** {metrics_payload['top3_accuracy']:.4f}",
        f"- **Expected Calibration Error (10 bins):** {metrics_payload['expected_calibration_error']:.5f}",
        f"- **Inference Latency:** {metrics_payload['inference_latency_ms_per_recording']:.2f} ms/recording ({device.type})",
        f"- **Weak-Label Segment Match Rate (informational only; not ground-truth accuracy):** {seg_weak_acc:.4f}",
        "",
        "## Per-Species Recording-Level Metrics",
        "| Species | Common Name | Precision | Recall | F1 | Support |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in per_species_rows:
        lines.append(
            f"| `{r['species_code']}` | {r['common_name']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1_score']:.4f} | {r['support']} |"
        )
    lines.extend(["", "## Top Confused Species Pairs"])
    for cp in confused_pairs[:8]:
        lines.append(f"- `{cp['true_species']}` -> `{cp['predicted_species']}`: **{cp['count']}**")
    lines.extend(["", "## Subgroup Error Diagnostics (Recording-Level)"])
    for name, sg in subgroups.items():
        lines.append(f"- **{name}:** n={sg['sample_count']}, acc={sg['accuracy']}, mean_conf={sg['mean_confidence']}")
    (reports_dir / "audio_baseline_report.md").write_text("\n".join(lines), encoding="utf-8")

    return metrics_payload
