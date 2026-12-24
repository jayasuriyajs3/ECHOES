"""Validation evaluation, calibration (ECE), subgroup & confusion analysis for EfficientNet-B0."""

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
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch

from echoes.vision.dataset import EchoesImageDataset, create_image_dataloader
from echoes.vision.model import EfficientNetB0Classifier


def compute_expected_calibration_error(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute top-label Expected Calibration Error (ECE) across n_bins equal-width bins."""
    if probs.size == 0:
        return 0.0, []
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows: list[dict[str, Any]] = []
    n = len(targets)

    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / n) * gap
        else:
            avg_conf = None
            avg_acc = None
            gap = 0.0
        bin_rows.append(
            {
                "bin_index": i,
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "avg_confidence": round(avg_conf, 4) if avg_conf is not None else None,
                "avg_accuracy": round(avg_acc, 4) if avg_acc is not None else None,
                "abs_gap": round(gap, 4),
            }
        )
    return round(float(ece), 5), bin_rows


def evaluate_image_validation(
    project_root: Path,
    model_dir: Path,
    val_manifest: Path | None = None,
    qa_csv: Path | None = None,
    reports_dir: Path | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate best_model.pt strictly on image_validation.csv and export metrics/reports."""
    model_dir = Path(model_dir)
    reports_dir = Path(reports_dir) if reports_dir is not None else (project_root / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = model_dir / "best_model.pt"
    mapping_path = model_dir / "class_mapping.json"
    val_csv = val_manifest or (project_root / "datasets" / "splits" / "image_validation.csv")
    image_qa_csv = qa_csv or (reports_dir / "image_quality_assessment.csv")

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    species_to_idx = mapping["species_to_idx"]
    idx_to_species = {int(k): v for k, v in mapping["idx_to_species"].items()}
    class_names = [idx_to_species[i] for i in range(mapping["num_classes"])]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)

    model = EfficientNetB0Classifier(
        num_classes=mapping["num_classes"],
        dropout_rate=float(ckpt.get("model_config", {}).get("dropout_rate", 0.3)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_ds = EchoesImageDataset(
        val_csv,
        project_root=project_root,
        species_to_idx=species_to_idx,
        expected_split="VALIDATION",
    )
    val_loader = create_image_dataloader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs: list[np.ndarray] = []
    all_targets: list[int] = []
    all_obs_ids: list[str] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for images, targets, obs_ids in val_loader:
            images = images.to(device, non_blocking=True)
            probs = model.predict_probabilities(images).cpu().numpy()
            all_probs.append(probs)
            all_targets.extend(targets.tolist())
            all_obs_ids.extend(list(obs_ids))
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_infer_sec = time.perf_counter() - t0

    probs_mat = np.vstack(all_probs)
    y_true = np.array(all_targets, dtype=np.int64)
    y_pred = probs_mat.argmax(axis=1)
    confs = probs_mat.max(axis=1)

    # Top-3 accuracy
    top3_idx = np.argsort(-probs_mat, axis=1)[:, :3]
    top3_hits = np.array([y_true[i] in top3_idx[i] for i in range(len(y_true))], dtype=bool)
    top3_acc = float(top3_hits.mean())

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

    # Per-species report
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
    pd.DataFrame(per_species_rows).to_csv(reports_dir / "image_classification_report.csv", index=False)

    # Merge QA indicators & build validation predictions CSV
    val_df_raw = val_ds.df
    qa_lookup: dict[str, dict[str, Any]] = {}
    if image_qa_csv.is_file():
        qa_df = pd.read_csv(image_qa_csv, low_memory=False)
        qa_lookup = qa_df.set_index("observation_id").to_dict(orient="index")

    pred_rows: list[dict[str, Any]] = []
    for i, oid in enumerate(all_obs_ids):
        true_sp = idx_to_species[int(y_true[i])]
        pred_sp = idx_to_species[int(y_pred[i])]
        row_probs = probs_mat[i]
        sorted_idxs = np.argsort(-row_probs)
        top3 = [
            {"species_code": idx_to_species[int(j)], "probability": round(float(row_probs[j]), 5)}
            for j in sorted_idxs[:3]
        ]
        entropy = float(-np.sum(row_probs * np.log(np.maximum(row_probs, 1e-12))))
        margin = float(row_probs[sorted_idxs[0]] - row_probs[sorted_idxs[1]]) if len(sorted_idxs) > 1 else 1.0
        qa = qa_lookup.get(oid, {})
        qflags = str(qa.get("quality_flags") or val_df_raw.iloc[i].get("quality_flags") or "CLEAN")

        pred_rows.append(
            {
                "observation_id": oid,
                "local_path": val_df_raw.iloc[i]["local_path"],
                "ground_truth_species": true_sp,
                "predicted_species": pred_sp,
                "correct": bool(y_pred[i] == y_true[i]),
                "confidence": round(float(confs[i]), 5),
                "top3_hit": bool(top3_hits[i]),
                "top1_species": top3[0]["species_code"],
                "top1_prob": top3[0]["probability"],
                "top2_species": top3[1]["species_code"] if len(top3) > 1 else "",
                "top2_prob": top3[1]["probability"] if len(top3) > 1 else 0.0,
                "top3_species": top3[2]["species_code"] if len(top3) > 2 else "",
                "top3_prob": top3[2]["probability"] if len(top3) > 2 else 0.0,
                "prediction_entropy": round(entropy, 5),
                "confidence_margin": round(margin, 5),
                "blur_laplacian_var": qa.get("blur_laplacian_var"),
                "brightness_mean": qa.get("brightness_mean"),
                "contrast_std": qa.get("contrast_std"),
                "quality_flags": qflags,
                "probability_distribution_json": json.dumps(
                    {idx_to_species[k]: round(float(row_probs[k]), 5) for k in range(len(class_names))}
                ),
            }
        )

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(reports_dir / "image_validation_predictions.csv", index=False)

    # Most confused pairs
    confused_pairs: list[dict[str, Any]] = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_species": class_names[i],
                        "predicted_species": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    # High-confidence errors & low-confidence correct predictions
    high_conf_err = pred_df[(~pred_df["correct"]) & (pred_df["confidence"] >= 0.70)].sort_values(
        "confidence", ascending=False
    )
    low_conf_ok = pred_df[(pred_df["correct"]) & (pred_df["confidence"] < 0.50)].sort_values(
        "confidence", ascending=True
    )

    # Subgroup metrics (report sample counts explicitly; avoid inflated claims on tiny slices)
    blurry_mask = pred_df["quality_flags"].str.contains("BLURRY_LAPLACIAN_LT_100|EXTREME_BLUR_LT_30", na=False)
    low_light_mask = pred_df["quality_flags"].str.contains("LOW_LIGHT_LT_45", na=False)
    clean_mask = pred_df["quality_flags"] == "CLEAN"

    def _subgroup_stats(mask: pd.Series) -> dict[str, Any]:
        sub = pred_df[mask]
        cnt = int(len(sub))
        if cnt == 0:
            return {"sample_count": 0, "accuracy": None, "mean_confidence": None}
        return {
            "sample_count": cnt,
            "accuracy": round(float(sub["correct"].mean()), 4),
            "mean_confidence": round(float(sub["confidence"].mean()), 4),
            "sufficient_sample": cnt >= 5,
        }

    metrics_payload = {
        "evaluation_split": "VALIDATION_ONLY",
        "best_epoch": int(ckpt.get("epoch", 0)),
        "sample_count": int(len(y_true)),
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "macro_precision": round(float(macro_p), 5),
        "macro_recall": round(float(macro_r), 5),
        "macro_f1": round(float(macro_f1), 5),
        "weighted_f1": round(float(weighted_f1), 5),
        "top3_accuracy": round(top3_acc, 5),
        "expected_calibration_error": ece,
        "ece_bins": ece_bins,
        "inference_latency_total_sec": round(float(total_infer_sec), 4),
        "inference_latency_ms_per_image": round(1000.0 * float(total_infer_sec) / max(1, len(y_true)), 3),
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "normalized_confusion_matrix": np.round(cm_norm, 4).tolist(),
        "per_species": per_species_rows,
        "top_confused_pairs": confused_pairs[:10],
        "incorrect_high_confidence_count": int(len(high_conf_err)),
        "low_confidence_correct_count": int(len(low_conf_ok)),
        "subgroups": {
            "clean": _subgroup_stats(clean_mask),
            "blurry": _subgroup_stats(blurry_mask),
            "low_light": _subgroup_stats(low_light_mask),
        },
    }

    (model_dir / "validation_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    # Generate markdown report
    lines = [
        "# ECHOES Phase 4A — Image Baseline Validation Report",
        "",
        "**Model:** EfficientNet-B0 (10-class Closed-Set Baseline, ImageNet-1K Pretrained)",
        f"**Evaluation Split:** `VALIDATION` ONLY (`n = {len(y_true)}`, zero test or unfamiliar exposure)",
        f"**Best Checkpoint Epoch:** {metrics_payload['best_epoch']}",
        "",
        "## Summary Validation Metrics",
        f"- **Accuracy:** {metrics_payload['accuracy']:.4f}",
        f"- **Balanced Accuracy:** {metrics_payload['balanced_accuracy']:.4f}",
        f"- **Macro F1:** {metrics_payload['macro_f1']:.4f}",
        f"- **Weighted F1:** {metrics_payload['weighted_f1']:.4f}",
        f"- **Top-3 Accuracy:** {metrics_payload['top3_accuracy']:.4f}",
        f"- **Expected Calibration Error (10 bins):** {metrics_payload['expected_calibration_error']:.5f}",
        f"- **Inference Latency:** {metrics_payload['inference_latency_ms_per_image']:.2f} ms/image ({device.type})",
        "",
        "## Per-Species Validation Metrics",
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

    lines.extend(
        [
            "",
            "## Quality Subgroup Performance (Validation Only)",
            f"- **Clean (`CLEAN`):** n={metrics_payload['subgroups']['clean']['sample_count']}, acc={metrics_payload['subgroups']['clean']['accuracy']}",
            f"- **Blurry (`Laplacian < 100`):** n={metrics_payload['subgroups']['blurry']['sample_count']}, acc={metrics_payload['subgroups']['blurry']['accuracy']}",
            f"- **Low-light (`Mean < 45`):** n={metrics_payload['subgroups']['low_light']['sample_count']}, acc={metrics_payload['subgroups']['low_light']['accuracy']}",
            f"- **Incorrect high-confidence (`>=0.70`):** {len(high_conf_err)}",
            f"- **Correct low-confidence (`<0.50`):** {len(low_conf_ok)}",
        ]
    )
    (reports_dir / "image_baseline_report.md").write_text("\n".join(lines), encoding="utf-8")

    return metrics_payload
