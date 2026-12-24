"""Grouped cross-fitted scalar temperature scaling for closed-set audio & image baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
import torch
import torch.nn.functional as F

from echoes.audio.dataset import (
    EchoesAudioBagDataset,
    create_audio_dataloader,
    load_audio_normalization_stats,
)
from echoes.audio.model import EfficientNetB0AudioMIL
from echoes.vision.dataset import EchoesImageDataset, create_image_dataloader
from echoes.vision.evaluator import compute_expected_calibration_error
from echoes.vision.model import EfficientNetB0Classifier


def extract_frozen_image_validation_logits(
    project_root: Path,
    model_dir: Path,
    val_manifest: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Recompute raw FP32 validation logits directly from frozen image checkpoint."""
    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    species_to_idx = mapping["species_to_idx"]
    val_csv = val_manifest or (project_root / "datasets" / "splits" / "image_validation.csv")

    ds = EchoesImageDataset(
        val_csv,
        project_root=project_root,
        species_to_idx=species_to_idx,
        expected_split="VALIDATION",
    )
    loader = create_image_dataloader(ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False)
    model = EfficientNetB0Classifier(
        num_classes=mapping["num_classes"],
        dropout_rate=float(ckpt.get("model_config", {}).get("dropout_rate", 0.3)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logits_list: list[np.ndarray] = []
    targets_list: list[int] = []
    obs_ids: list[str] = []
    with torch.inference_mode():
        for images, targets, oids in loader:
            images = images.to(device, non_blocking=True)
            logits_list.append(model(images).cpu().numpy().astype(np.float64))
            targets_list.extend(targets.tolist())
            obs_ids.extend(list(oids))

    groups = ds.df["split_group_id"].astype(str).to_numpy()
    return np.vstack(logits_list), np.array(targets_list, dtype=np.int64), obs_ids, groups


def extract_frozen_audio_validation_logits(
    project_root: Path,
    model_dir: Path,
    val_manifest: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Recompute raw FP32 recording-level MIL validation logits directly from frozen audio checkpoint."""
    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    species_to_idx = mapping["species_to_idx"]
    norm_mean, norm_std, prep_cfg = load_audio_normalization_stats(
        project_root / "datasets" / "processed" / "audio_normalization_stats.json"
    )
    val_csv = val_manifest or (project_root / "datasets" / "splits" / "audio_validation.csv")
    seg_csv = project_root / "datasets" / "splits" / "audio_segments_manifest.csv"
    mel_cache = project_root / "datasets" / "interim" / "audio_mel_cache"

    ds = EchoesAudioBagDataset(
        recording_manifest_or_df=val_csv,
        segments_manifest_or_df=seg_csv,
        project_root=project_root,
        species_to_idx=species_to_idx,
        norm_mean=norm_mean,
        norm_std=norm_std,
        preprocess_cfg=prep_cfg,
        expected_split="VALIDATION",
        max_segments_per_bag=None,
        training_mode=False,
        cache_dir=mel_cache,
    )
    loader = create_audio_dataloader(ds, batch_size=1, shuffle=False, num_workers=0)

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

    logits_list: list[np.ndarray] = []
    targets_list: list[int] = []
    obs_ids: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            bags = batch["bags"].to(device, non_blocking=True)
            bag_mask = batch["bag_mask"].to(device, non_blocking=True)
            rec_logits, _, _ = model.forward_bag(bags, bag_mask=bag_mask)
            logits_list.append(rec_logits.cpu().numpy().astype(np.float64))
            targets_list.append(int(batch["labels"][0].item()))
            obs_ids.extend(batch["observation_ids"])

    groups = ds.rec_df["split_group_id"].astype(str).to_numpy()
    return np.vstack(logits_list), np.array(targets_list, dtype=np.int64), obs_ids, groups


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by positive scalar temperature and return softmax probabilities."""
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be strictly positive, got {temperature}")
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def compute_nll(probs: np.ndarray, targets: np.ndarray) -> float:
    """Compute multiclass negative log-likelihood."""
    clipped = np.clip(probs, 1e-12, 1.0)
    idx = np.arange(len(targets))
    return float(-np.mean(np.log(clipped[idx, targets])))


def compute_brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
    """Compute multiclass Brier score: mean over samples of sum_c (p_c - y_c)^2."""
    n, c = probs.shape
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), targets] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def fit_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
) -> float:
    """Optimize strictly positive scalar temperature T=exp(log_t) minimizing NLL."""
    logits_t = torch.tensor(logits, dtype=torch.float64)
    targets_t = torch.tensor(targets, dtype=torch.long)

    def _objective(log_t_arr: np.ndarray) -> float:
        temp = float(np.clip(np.exp(log_t_arr[0]), min_temp, max_temp))
        loss = F.cross_entropy(logits_t / temp, targets_t)
        return float(loss.item())

    bounds = [(float(np.log(min_temp)), float(np.log(max_temp)))]
    res = optimize.minimize(_objective, x0=np.array([0.0]), method="L-BFGS-B", bounds=bounds)
    opt_temp = float(np.clip(np.exp(res.x[0]), min_temp, max_temp))
    return opt_temp


def summarize_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    high_conf_threshold: float = 0.70,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute NLL, ECE, Brier, Accuracy, Macro F1, Mean Confidence, and high-conf errors."""
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    ece, bins = compute_expected_calibration_error(probs, targets, n_bins=n_bins)
    return {
        "nll": round(compute_nll(probs, targets), 5),
        "ece": round(float(ece), 5),
        "brier_score": round(compute_brier_score(probs, targets), 5),
        "accuracy": round(float(accuracy_score(targets, preds)), 5),
        "macro_f1": round(float(f1_score(targets, preds, average="macro", zero_division=0)), 5),
        "mean_confidence": round(float(confs.mean()), 5),
        "incorrect_high_conf_count": int(((preds != targets) & (confs >= high_conf_threshold)).sum()),
        "high_conf_threshold": high_conf_threshold,
        "ece_bins": bins,
    }


def cross_fit_temperature_scaling(
    logits: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Perform grouped cross-fitting within validation data to prevent optimistic T estimation."""
    unique_groups = len(set(groups))
    k = min(n_splits, unique_groups)
    if k < 2:
        raise ValueError("Need at least 2 distinct groups for cross-fitted calibration")

    try:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        split_iter = list(splitter.split(logits, targets, groups))
    except Exception:
        splitter = GroupKFold(n_splits=k)
        split_iter = list(splitter.split(logits, targets, groups))

    oof_probs = np.zeros_like(logits, dtype=np.float64)
    fold_temps: list[float] = []
    fold_group_leakage = 0

    for fold_idx, (fit_idx, eval_idx) in enumerate(split_iter):
        fit_groups = set(groups[fit_idx].tolist())
        eval_groups = set(groups[eval_idx].tolist())
        fold_group_leakage += len(fit_groups & eval_groups)

        t_fold = fit_temperature_scaling(logits[fit_idx], targets[fit_idx])
        fold_temps.append(round(float(t_fold), 5))
        oof_probs[eval_idx] = apply_temperature_scaling(logits[eval_idx], t_fold)

    if fold_group_leakage != 0:
        raise RuntimeError(f"Group leakage detected inside calibration cross-fitting: {fold_group_leakage}")

    uncal_probs = apply_temperature_scaling(logits, 1.0)
    full_temp = fit_temperature_scaling(logits, targets)
    full_cal_probs = apply_temperature_scaling(logits, full_temp)

    # Verify exact class-ranking & argmax preservation across T > 0
    rankings_preserved_oof = bool(
        np.array_equal(np.argsort(-uncal_probs, axis=1), np.argsort(-oof_probs, axis=1))
    )
    rankings_preserved_full = bool(
        np.array_equal(np.argsort(-uncal_probs, axis=1), np.argsort(-full_cal_probs, axis=1))
    )
    preds_preserved = bool(
        np.array_equal(uncal_probs.argmax(axis=1), oof_probs.argmax(axis=1))
        and np.array_equal(uncal_probs.argmax(axis=1), full_cal_probs.argmax(axis=1))
    )

    return {
        "n_observations": int(len(targets)),
        "n_folds": k,
        "unique_groups": unique_groups,
        "fold_group_leakage": fold_group_leakage,
        "cross_fitted_fold_temperatures": fold_temps,
        "cross_fitted_mean_temperature": round(float(np.mean(fold_temps)), 5),
        "final_full_val_temperature": round(float(full_temp), 5),
        "class_rankings_preserved_oof": rankings_preserved_oof,
        "class_rankings_preserved_full": rankings_preserved_full,
        "predicted_labels_preserved": preds_preserved,
        "uncalibrated": summarize_calibration_metrics(uncal_probs, targets),
        "cross_fitted_calibrated": summarize_calibration_metrics(oof_probs, targets),
        "full_val_calibrated": summarize_calibration_metrics(full_cal_probs, targets),
        "uncalibrated_probs": uncal_probs,
        "oof_calibrated_probs": oof_probs,
        "full_calibrated_probs": full_cal_probs,
    }
