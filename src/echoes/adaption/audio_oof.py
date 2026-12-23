"""Phase 4D 5-fold grouped out-of-fold (OOF) audio MIL training & evidence extraction."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn

from echoes.audio.dataset import (
    EchoesAudioBagDataset,
    create_audio_dataloader,
    load_audio_normalization_stats,
)
from echoes.audio.model import EfficientNetB0AudioMIL
from echoes.audio.trainer import (
    AudioTrainingConfig,
    _build_stage_optimizer_and_scheduler,
    _evaluate_val_epoch,
    _is_cuda_oom,
    compute_smoothed_class_weights,
)
from echoes.evaluation.calibration import (
    apply_temperature_scaling,
    fit_temperature_scaling,
)
from echoes.vision.dataset import set_global_seed
from echoes.vision.evaluator import compute_expected_calibration_error


def _compute_entropy(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1)


def compute_fold_audio_norm_stats(dataset: EchoesAudioBagDataset) -> tuple[float, float]:
    """Compute log-mel mean and std strictly across an inner-training dataset's usable segments."""
    total_count = 0
    total_sum = 0.0
    total_sq = 0.0
    for idx in range(len(dataset)):
        row = dataset.rec_df.iloc[idx]
        obs_id = str(row["observation_id"])
        rel_path = str(row["local_path"])
        raw_mels, _ = dataset._load_or_compute_raw_mels(obs_id, rel_path)
        usable = dataset.usable_segment_indices[idx]
        sel = raw_mels[usable].astype(np.float64)
        total_count += int(sel.size)
        total_sum += float(sel.sum())
        total_sq += float(np.square(sel).sum())

    if total_count <= 0:
        raise RuntimeError("No spectrogram elements found for fold audio normalization computation.")
    mean = total_sum / total_count
    var = max(1e-12, (total_sq / total_count) - (mean * mean))
    return float(mean), float(np.sqrt(var))


def _infer_audio_logits_and_targets(
    model: EfficientNetB0AudioMIL,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """Run FP32 recording-level inference and extract segment disagreement stats."""
    model.eval()
    logits_list: list[np.ndarray] = []
    targets: list[int] = []
    obs_ids: list[str] = []
    seg_stats: list[dict[str, Any]] = []

    with torch.inference_mode():
        for batch in loader:
            bags = batch["bags"].to(device, non_blocking=True)
            bag_mask = batch["bag_mask"].to(device, non_blocking=True)
            y = batch["labels"]
            oids = batch["observation_ids"]

            rec_logits, _, seg_logits = model.forward_bag(bags, bag_mask=bag_mask)
            rec_np = rec_logits.cpu().numpy().astype(np.float64)
            seg_np = seg_logits.cpu().numpy().astype(np.float64)
            mask_np = bag_mask.cpu().numpy().astype(bool)

            for b in range(rec_np.shape[0]):
                logits_list.append(rec_np[b : b + 1])
                targets.append(int(y[b].item()))
                obs_ids.append(str(oids[b]))

                valid_seg_logits = seg_np[b][mask_np[b]]
                n_seg = int(valid_seg_logits.shape[0])
                rec_top1 = int(np.argmax(rec_np[b]))
                if n_seg > 0:
                    s_probs = apply_temperature_scaling(valid_seg_logits, 1.0)
                    s_preds = np.argmax(s_probs, axis=1)
                    agree_ratio = float(np.mean(s_preds == rec_top1))
                    disagreement = round(1.0 - agree_ratio, 6)
                    s_entropy = float(np.mean(_compute_entropy(s_probs)))
                    unique_preds = int(len(set(s_preds.tolist())))
                else:
                    agree_ratio = 1.0
                    disagreement = 0.0
                    s_entropy = 0.0
                    unique_preds = 1

                seg_stats.append(
                    {
                        "num_usable_segments": n_seg,
                        "segment_agreement_ratio": round(agree_ratio, 6),
                        "segment_disagreement_score": disagreement,
                        "segment_mean_entropy": round(s_entropy, 6),
                        "segment_unique_top1_classes": unique_preds,
                        "has_segment_disagreement": bool(unique_preds > 1),
                    }
                )

    return np.vstack(logits_list), np.array(targets, dtype=np.int64), obs_ids, seg_stats


def _train_single_audio_fold(
    fold_id: int,
    inner_val_fold: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    project_root: Path,
    species_to_idx: dict[str, int],
    prep_cfg: Any,
    mel_cache: Path,
    fold_dir: Path,
    cfg: AudioTrainingConfig,
    device: torch.device,
) -> tuple[Path, float, float, float, dict[str, Any]]:
    """Train fresh EfficientNet-B0 Audio MIL on 3 inner folds using fold-specific stats."""
    fold_seed = cfg.random_seed + fold_id * 100
    set_global_seed(fold_seed)

    # First construct unnormalized inner-train helper dataset purely to compute fold-only norm stats
    probe_ds = EchoesAudioBagDataset(
        recording_manifest_or_df=train_df,
        segments_manifest_or_df=seg_df,
        project_root=project_root,
        species_to_idx=species_to_idx,
        norm_mean=0.0,
        norm_std=1.0,
        preprocess_cfg=prep_cfg,
        expected_split="TRAIN",
        max_segments_per_bag=None,
        training_mode=False,
        cache_dir=mel_cache,
        seed=fold_seed,
    )
    fold_mean, fold_std = compute_fold_audio_norm_stats(probe_ds)
    del probe_ds

    class_weights = compute_smoothed_class_weights(
        train_df, species_to_idx=species_to_idx, power=cfg.class_weight_power
    ).to(device)

    train_ds = EchoesAudioBagDataset(
        recording_manifest_or_df=train_df,
        segments_manifest_or_df=seg_df,
        project_root=project_root,
        species_to_idx=species_to_idx,
        norm_mean=fold_mean,
        norm_std=fold_std,
        preprocess_cfg=prep_cfg,
        expected_split="TRAIN",
        max_segments_per_bag=cfg.train_segments_per_recording,
        training_mode=True,
        cache_dir=mel_cache,
        seed=fold_seed,
    )
    val_ds = EchoesAudioBagDataset(
        recording_manifest_or_df=val_df,
        segments_manifest_or_df=seg_df,
        project_root=project_root,
        species_to_idx=species_to_idx,
        norm_mean=fold_mean,
        norm_std=fold_std,
        preprocess_cfg=prep_cfg,
        expected_split="TRAIN",
        max_segments_per_bag=cfg.val_segments_per_recording,
        training_mode=False,
        cache_dir=mel_cache,
        seed=fold_seed,
    )

    batch_size = cfg.batch_size
    while batch_size >= cfg.min_batch_size:
        try:
            train_loader = create_audio_dataloader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                seed=fold_seed,
            )
            val_loader = create_audio_dataloader(
                val_ds,
                batch_size=1,
                shuffle=False,
                num_workers=cfg.num_workers,
                seed=fold_seed,
            )

            # Fresh ImageNet initialization (never Phase 4B checkpoint)
            model = EfficientNetB0AudioMIL(
                num_classes=len(species_to_idx),
                dropout_rate=cfg.dropout_rate,
                pretrained=True,
                mil_pooling=cfg.mil_pooling,
                topk_fraction=cfg.topk_fraction,
            ).to(device)

            train_criterion = nn.CrossEntropyLoss(weight=class_weights)
            val_criterion = nn.CrossEntropyLoss()
            use_amp = bool(cfg.mixed_precision and device.type == "cuda")
            scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

            best_macro_f1 = -1.0
            best_epoch = 0
            no_improve_stage2 = 0
            best_ckpt_path = fold_dir / "best_model.pt"
            history: list[dict[str, Any]] = []

            optimizer, scheduler = _build_stage_optimizer_and_scheduler(model, stage=1, cfg=cfg)
            stage1_epochs = min(cfg.stage1_epochs, cfg.max_total_epochs)

            for epoch in range(1, cfg.max_total_epochs + 1):
                if epoch == stage1_epochs + 1:
                    optimizer, scheduler = _build_stage_optimizer_and_scheduler(model, stage=2, cfg=cfg)

                stage = 1 if epoch <= stage1_epochs else 2
                t0 = time.perf_counter()
                model.set_train_mode_respecting_frozen_bn()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                total_loss = 0.0
                total_items = 0
                correct = 0

                for batch in train_loader:
                    bags = batch["bags"].to(device, non_blocking=True)
                    bag_mask = batch["bag_mask"].to(device, non_blocking=True)
                    targets = batch["labels"].to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        rec_logits = model(bags, bag_mask=bag_mask)
                        loss = train_criterion(rec_logits, targets)
                    scaler.scale(loss).backward()
                    if cfg.grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            cfg.grad_clip_norm,
                        )
                    scaler.step(optimizer)
                    scaler.update()

                    bs = targets.size(0)
                    total_loss += float(loss.item()) * bs
                    total_items += bs
                    correct += int((torch.argmax(rec_logits, dim=-1) == targets).sum().item())

                scheduler.step()
                val_metrics = _evaluate_val_epoch(model, val_loader, val_criterion, device, use_amp)
                dt = time.perf_counter() - t0
                peak_mb = (
                    float(torch.cuda.max_memory_allocated(device) / (1024**2))
                    if device.type == "cuda"
                    else 0.0
                )

                rec = {
                    "epoch": epoch,
                    "stage": stage,
                    "train_loss": total_loss / max(1, total_items),
                    "train_acc": correct / max(1, total_items),
                    "val_loss": val_metrics["val_loss"],
                    "val_acc": val_metrics["val_acc"],
                    "val_macro_f1": val_metrics["val_macro_f1"],
                    "duration_sec": round(dt, 2),
                    "peak_gpu_mb": round(peak_mb, 1),
                }
                history.append(rec)
                print(
                    f"[Audio OOF Fold {fold_id} | Ep {epoch:02d}/{cfg.max_total_epochs} S{stage}] "
                    f"tr_loss={rec['train_loss']:.4f} tr_acc={rec['train_acc']:.3f} "
                    f"in_val_loss={rec['val_loss']:.4f} in_val_acc={rec['val_acc']:.3f} "
                    f"in_val_f1={rec['val_macro_f1']:.3f} ({rec['duration_sec']:.1f}s)"
                )

                if val_metrics["val_macro_f1"] > best_macro_f1 + 1e-6:
                    best_macro_f1 = val_metrics["val_macro_f1"]
                    best_epoch = epoch
                    no_improve_stage2 = 0
                    torch.save(
                        {
                            "fold_id": fold_id,
                            "inner_val_fold": inner_val_fold,
                            "epoch": epoch,
                            "best_inner_val_macro_f1": best_macro_f1,
                            "fold_norm_mean": fold_mean,
                            "fold_norm_std": fold_std,
                            "model_state_dict": model.state_dict(),
                            "species_to_idx": species_to_idx,
                        },
                        best_ckpt_path,
                    )
                elif stage == 2:
                    no_improve_stage2 += 1
                    if no_improve_stage2 >= cfg.early_stopping_patience:
                        print(f"[Audio OOF Fold {fold_id}] Early stopping at epoch {epoch} (best={best_epoch})")
                        break

            # Reload best inner checkpoint and fit inner-only temperature
            ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            inner_logits, inner_targets, _, _ = _infer_audio_logits_and_targets(model, val_loader, device)
            fold_temp = fit_temperature_scaling(inner_logits, inner_targets)

            train_summary = {
                "fold_id": fold_id,
                "inner_val_fold": inner_val_fold,
                "inner_train_recordings": int(len(train_df)),
                "inner_val_recordings": int(len(val_df)),
                "fold_norm_mean": round(float(fold_mean), 6),
                "fold_norm_std": round(float(fold_std), 6),
                "best_epoch": int(best_epoch),
                "best_inner_val_macro_f1": float(best_macro_f1),
                "inner_fitted_temperature": float(fold_temp),
                "batch_size_used": int(batch_size),
                "history": history,
            }

            del model, optimizer, scheduler, scaler, train_criterion, val_criterion
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return best_ckpt_path, fold_mean, fold_std, fold_temp, train_summary

        except RuntimeError as exc:
            if _is_cuda_oom(exc) and batch_size > cfg.min_batch_size:
                batch_size = max(cfg.min_batch_size, batch_size // 2)
                print(f"[Audio OOF Fold {fold_id}] CUDA OOM -> reducing batch_size to {batch_size}")
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            raise

    raise RuntimeError(f"Audio OOF fold {fold_id} failed even at min_batch_size={cfg.min_batch_size}")


def run_audio_oof_pipeline(
    project_root: Path,
    cfg: AudioTrainingConfig | None = None,
    force_retrain: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute 5-fold grouped audio OOF training + prediction export."""
    cfg = cfg or AudioTrainingConfig()
    splits_dir = project_root / "datasets" / "splits"
    adaption_dir = project_root / "datasets" / "adaption" / "input"
    oof_root = project_root / "models" / "oof" / "audio_baseline"
    oof_root.mkdir(parents=True, exist_ok=True)
    adaption_dir.mkdir(parents=True, exist_ok=True)

    mapping = json.loads(
        (project_root / "models" / "trained" / "audio_baseline" / "class_mapping.json").read_text(encoding="utf-8")
    )
    species_to_idx: dict[str, int] = mapping["species_to_idx"]
    idx_to_species: dict[int, str] = {int(v): k for k, v in species_to_idx.items()}

    # Load preprocessing config only (norm stats are recomputed strictly per fold)
    _, _, prep_cfg = load_audio_normalization_stats(
        project_root / "datasets" / "processed" / "audio_normalization_stats.json"
    )
    mel_cache = project_root / "datasets" / "interim" / "audio_mel_cache"

    aud_train = pd.read_csv(splits_dir / "audio_train.csv", low_memory=False)
    aud_plan = pd.read_csv(splits_dir / "audio_train_oof_plan.csv", low_memory=False)
    seg_df = pd.read_csv(splits_dir / "audio_segments_manifest.csv", low_memory=False)

    merged = aud_train.merge(
        aud_plan[["observation_id", "oof_fold_id"]],
        on="observation_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(aud_plan):
        raise ValueError(f"Merged audio OOF plan mismatch: {len(merged)} != {len(aud_plan)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Audio OOF device: {device} | Total recordings: {len(merged)}")

    fold_dfs: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold_id in sorted(int(f) for f in merged["oof_fold_id"].unique()):
        fold_dir = oof_root / f"fold_{fold_id}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        pred_path = fold_dir / f"fold_{fold_id}_predictions.csv"
        meta_path = fold_dir / f"fold_{fold_id}_metrics.json"

        outer_df = merged[merged["oof_fold_id"] == fold_id].copy().reset_index(drop=True)

        if not force_retrain and pred_path.is_file() and meta_path.is_file():
            existing_pred = pd.read_csv(pred_path, low_memory=False)
            if set(existing_pred["observation_id"].astype(str)) == set(outer_df["observation_id"].astype(str)):
                print(f"[Audio OOF Fold {fold_id}] Resuming from verified cached fold predictions ({len(existing_pred)} rows)")
                fold_dfs.append(existing_pred)
                fold_summaries.append(json.loads(meta_path.read_text(encoding="utf-8")))
                continue

        inner_val_fold = (fold_id + 1) % 5
        inner_train_df = merged[~merged["oof_fold_id"].isin([fold_id, inner_val_fold])].copy().reset_index(drop=True)
        inner_val_df = merged[merged["oof_fold_id"] == inner_val_fold].copy().reset_index(drop=True)

        # Group isolation sanity check
        outer_groups = set(outer_df["split_group_id"].astype(str))
        inner_tr_groups = set(inner_train_df["split_group_id"].astype(str))
        inner_va_groups = set(inner_val_df["split_group_id"].astype(str))
        if (outer_groups & inner_tr_groups) or (outer_groups & inner_va_groups) or (inner_tr_groups & inner_va_groups):
            raise RuntimeError(f"Audio split group leakage detected inside fold {fold_id}")

        ckpt_path, fold_mean, fold_std, fold_temp, train_summary = _train_single_audio_fold(
            fold_id=fold_id,
            inner_val_fold=inner_val_fold,
            train_df=inner_train_df,
            val_df=inner_val_df,
            seg_df=seg_df,
            project_root=project_root,
            species_to_idx=species_to_idx,
            prep_cfg=prep_cfg,
            mel_cache=mel_cache,
            fold_dir=fold_dir,
            cfg=cfg,
            device=device,
        )

        # Inference on strictly unseen outer fold k using fold's inner normalization stats
        outer_ds = EchoesAudioBagDataset(
            recording_manifest_or_df=outer_df,
            segments_manifest_or_df=seg_df,
            project_root=project_root,
            species_to_idx=species_to_idx,
            norm_mean=fold_mean,
            norm_std=fold_std,
            preprocess_cfg=prep_cfg,
            expected_split="TRAIN",
            max_segments_per_bag=None,
            training_mode=False,
            cache_dir=mel_cache,
            seed=cfg.random_seed,
        )
        outer_loader = create_audio_dataloader(
            outer_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers, seed=cfg.random_seed
        )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = EfficientNetB0AudioMIL(
            num_classes=len(species_to_idx),
            dropout_rate=cfg.dropout_rate,
            pretrained=False,
            mil_pooling=cfg.mil_pooling,
            topk_fraction=cfg.topk_fraction,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        raw_logits, targets, obs_ids, seg_stats = _infer_audio_logits_and_targets(model, outer_loader, device)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        raw_probs = apply_temperature_scaling(raw_logits, 1.0)
        cal_probs = apply_temperature_scaling(raw_logits, fold_temp)
        raw_ent = _compute_entropy(raw_probs)
        cal_ent = _compute_entropy(cal_probs)

        rows: list[dict[str, Any]] = []
        for i, oid in enumerate(obs_ids):
            rp = raw_probs[i]
            cp = cal_probs[i]
            order_r = np.argsort(-rp)
            top1_idx = int(order_r[0])
            top2_idx = int(order_r[1])
            top3_idx = int(order_r[2])
            gt_idx = int(targets[i])

            top3_payload = [
                {
                    "species_code": idx_to_species[int(idx)],
                    "raw_prob": round(float(rp[int(idx)]), 6),
                    "calibrated_prob": round(float(cp[int(idx)]), 6),
                }
                for idx in (top1_idx, top2_idx, top3_idx)
            ]

            rows.append(
                {
                    "observation_id": oid,
                    "modality": "audio",
                    "oof_fold_id": fold_id,
                    "inner_val_fold_id": inner_val_fold,
                    "inner_fitted_temperature": round(float(fold_temp), 6),
                    "fold_norm_mean": round(float(fold_mean), 6),
                    "fold_norm_std": round(float(fold_std), 6),
                    "ground_truth_species": idx_to_species[gt_idx],
                    "predicted_species": idx_to_species[top1_idx],
                    "correct": bool(top1_idx == gt_idx),
                    "raw_confidence": round(float(rp[top1_idx]), 6),
                    "raw_top2_confidence": round(float(rp[top2_idx]), 6),
                    "raw_margin": round(float(rp[top1_idx] - rp[top2_idx]), 6),
                    "raw_entropy": round(float(raw_ent[i]), 6),
                    "calibrated_confidence": round(float(cp[top1_idx]), 6),
                    "calibrated_top2_confidence": round(float(cp[top2_idx]), 6),
                    "calibrated_margin": round(float(cp[top1_idx] - cp[top2_idx]), 6),
                    "calibrated_entropy": round(float(cal_ent[i]), 6),
                    "top2_species": idx_to_species[top2_idx],
                    "top3_species": idx_to_species[top3_idx],
                    "top3_predictions_json": json.dumps(top3_payload),
                    "raw_logits_json": json.dumps([round(float(x), 6) for x in raw_logits[i]]),
                    **seg_stats[i],
                }
            )

        pred_df = pd.DataFrame(rows)
        fold_acc = float(accuracy_score(targets, np.argmax(raw_probs, axis=1)))
        fold_f1 = float(f1_score(targets, np.argmax(raw_probs, axis=1), average="macro", zero_division=0))
        fold_raw_ece, _ = compute_expected_calibration_error(raw_probs, targets, n_bins=10)
        fold_cal_ece, _ = compute_expected_calibration_error(cal_probs, targets, n_bins=10)

        fold_metrics = {
            **train_summary,
            "outer_fold_count": int(len(pred_df)),
            "outer_accuracy": round(fold_acc, 6),
            "outer_macro_f1": round(fold_f1, 6),
            "outer_raw_ece": round(float(fold_raw_ece), 6),
            "outer_cal_ece": round(float(fold_cal_ece), 6),
        }
        pred_df.to_csv(pred_path, index=False)
        meta_path.write_text(json.dumps(fold_metrics, indent=2), encoding="utf-8")
        print(
            f"[Audio OOF Fold {fold_id} COMPLETE] n={len(pred_df)} acc={fold_acc:.4f} "
            f"macro_f1={fold_f1:.4f} T_fold={fold_temp:.4f} "
            f"ECE {fold_raw_ece:.5f} -> {fold_cal_ece:.5f}"
        )
        fold_dfs.append(pred_df)
        fold_summaries.append(fold_metrics)

    all_preds = pd.concat(fold_dfs, ignore_index=True)
    order_map = {oid: i for i, oid in enumerate(aud_train["observation_id"].astype(str))}
    all_preds["_ord"] = all_preds["observation_id"].map(order_map)
    all_preds = all_preds.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    if len(all_preds) != len(aud_plan) or all_preds["observation_id"].nunique() != len(aud_plan):
        raise RuntimeError(f"Expected {len(aud_plan)} unique audio OOF predictions, got {len(all_preds)}")

    gt_idx = all_preds["ground_truth_species"].map(species_to_idx).to_numpy(dtype=np.int64)
    logits_mat = np.array([json.loads(s) for s in all_preds["raw_logits_json"]], dtype=np.float64)
    raw_probs_all = apply_temperature_scaling(logits_mat, 1.0)
    cal_probs_all = np.vstack(
        [
            apply_temperature_scaling(logits_mat[i : i + 1], float(t))[0]
            for i, t in enumerate(all_preds["inner_fitted_temperature"])
        ]
    )

    pred_idx = np.argmax(raw_probs_all, axis=1)
    raw_ece_all, _ = compute_expected_calibration_error(raw_probs_all, gt_idx)
    cal_ece_all, _ = compute_expected_calibration_error(cal_probs_all, gt_idx)
    overall_summary = {
        "modality": "audio",
        "total_observations": int(len(all_preds)),
        "unique_observations": int(all_preds["observation_id"].nunique()),
        "oof_accuracy": round(float(accuracy_score(gt_idx, pred_idx)), 6),
        "oof_macro_f1": round(float(f1_score(gt_idx, pred_idx, average="macro", zero_division=0)), 6),
        "oof_raw_ece": round(float(raw_ece_all), 6),
        "oof_cal_ece": round(float(cal_ece_all), 6),
        "mean_inner_temperature": round(float(np.mean([f["inner_fitted_temperature"] for f in fold_summaries])), 6),
        "fold_summaries": [
            {k: v for k, v in fs.items() if k != "history"} for fs in fold_summaries
        ],
    }

    out_csv = adaption_dir / "audio_oof_evidence.csv"
    all_preds.to_csv(out_csv, index=False)
    out_json = project_root / "reports" / "audio_oof_summary.json"
    out_json.write_text(json.dumps(overall_summary, indent=2), encoding="utf-8")
    return all_preds, overall_summary
