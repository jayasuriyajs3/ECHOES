"""Two-stage GPU-aware transfer learning pipeline for EfficientNet-B0."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import yaml

from echoes.vision.dataset import (
    EchoesImageDataset,
    build_species_mapping,
    create_image_dataloader,
    set_global_seed,
)
from echoes.vision.model import EfficientNetB0Classifier


@dataclass
class ImageTrainingConfig:
    """Hyperparameters and two-stage schedule for Phase 4A baseline."""

    batch_size: int = 16
    min_batch_size: int = 4
    stage1_epochs: int = 5
    max_total_epochs: int = 25
    stage1_lr_head: float = 1e-3
    stage2_lr_head: float = 1e-4
    stage2_lr_backbone: float = 1e-5
    weight_decay: float = 0.01
    early_stopping_patience: int = 5
    unfreeze_last_n_blocks: int = 3
    dropout_rate: float = 0.3
    grad_clip_norm: float = 1.0
    mixed_precision: bool = True
    num_workers: int = 0
    random_seed: int = 42


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg


def _evaluate_val_epoch(
    model: EfficientNetB0Classifier,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.inference_mode():
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(1, total_items)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets))) if total_items else 0.0
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return {"val_loss": avg_loss, "val_acc": acc, "val_macro_f1": macro_f1}


def _build_stage_optimizer_and_scheduler(
    model: EfficientNetB0Classifier,
    stage: int,
    cfg: ImageTrainingConfig,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    if stage == 1:
        model.freeze_backbone()
        params = [
            {"params": [p for p in model.classifier.parameters() if p.requires_grad], "lr": cfg.stage1_lr_head}
        ]
        optimizer = torch.optim.AdamW(params, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.stage1_epochs), eta_min=cfg.stage1_lr_head * 0.1
        )
        return optimizer, scheduler

    model.unfreeze_last_blocks(cfg.unfreeze_last_n_blocks)
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    param_groups = [
        {"params": head_params, "lr": cfg.stage2_lr_head},
        {"params": backbone_params, "lr": cfg.stage2_lr_backbone},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    stage2_len = max(1, cfg.max_total_epochs - cfg.stage1_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage2_len, eta_min=cfg.stage2_lr_backbone * 0.1
    )
    return optimizer, scheduler


def train_image_baseline(
    project_root: Path,
    output_dir: Path,
    train_manifest: Path | None = None,
    val_manifest: Path | None = None,
    species_config_path: Path | None = None,
    cfg: ImageTrainingConfig | None = None,
    resume: bool = False,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Execute reproducible two-stage EfficientNet-B0 training with OOM recovery and checkpointing."""
    cfg = cfg or ImageTrainingConfig()
    set_global_seed(cfg.random_seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    species_cfg_path = species_config_path or (project_root / "configs" / "species.yaml")
    train_csv = train_manifest or (project_root / "datasets" / "splits" / "image_train.csv")
    val_csv = val_manifest or (project_root / "datasets" / "splits" / "image_validation.csv")

    mapping = build_species_mapping(species_cfg_path, output_path=output_dir / "class_mapping.json")
    species_to_idx = mapping["species_to_idx"]

    train_ds = EchoesImageDataset(
        train_csv,
        project_root=project_root,
        species_to_idx=species_to_idx,
        expected_split="TRAIN",
    )
    val_ds = EchoesImageDataset(
        val_csv,
        project_root=project_root,
        species_to_idx=species_to_idx,
        expected_split="VALIDATION",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.mixed_precision and device.type == "cuda")

    model = EfficientNetB0Classifier(
        num_classes=mapping["num_classes"],
        dropout_rate=cfg.dropout_rate,
        pretrained=pretrained,
    ).to(device)

    model_cfg_payload = {
        **model.to_config_dict(),
        "unfreeze_last_n_feature_blocks": cfg.unfreeze_last_n_blocks,
        "training_config": asdict(cfg),
        "device_trained_on": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (output_dir / "model_config.yaml").write_text(
        yaml.safe_dump(model_cfg_payload, sort_keys=False), encoding="utf-8"
    )

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    best_ckpt_path = output_dir / "best_model.pt"
    last_ckpt_path = output_dir / "last_checkpoint.pt"
    history_csv_path = output_dir / "training_history.csv"

    start_epoch = 1
    current_stage = 1
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_acc = 0.0
    no_improve_stage2 = 0
    history_rows: list[dict[str, Any]] = []
    batch_size = cfg.batch_size

    optimizer, scheduler = _build_stage_optimizer_and_scheduler(model, stage=1, cfg=cfg)

    if resume and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        current_stage = int(ckpt.get("stage", 1))
        optimizer, scheduler = _build_stage_optimizer_and_scheduler(model, stage=current_stage, cfg=cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_val_acc = float(ckpt.get("best_val_acc", 0.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        no_improve_stage2 = int(ckpt.get("no_improve_stage2", 0))
        history_rows = list(ckpt.get("history", []))
        batch_size = int(ckpt.get("batch_size", cfg.batch_size))

    train_start_wall = time.perf_counter()
    peak_gpu_mem_mb = 0.0

    for epoch in range(start_epoch, cfg.max_total_epochs + 1):
        # Transition Stage 1 -> Stage 2
        if epoch == cfg.stage1_epochs + 1 and current_stage == 1:
            current_stage = 2
            # Reload best Stage 1 weights before unfreezing final backbone blocks
            if best_ckpt_path.is_file():
                best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(best_ckpt["model_state_dict"])
            optimizer, scheduler = _build_stage_optimizer_and_scheduler(model, stage=2, cfg=cfg)
            no_improve_stage2 = 0

        epoch_t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        # Epoch execution with automatic CUDA OOM batch-size fallback
        while True:
            train_loader = create_image_dataloader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                seed=cfg.random_seed + epoch,
            )
            val_loader = create_image_dataloader(
                val_ds,
                batch_size=max(batch_size, 16),
                shuffle=False,
                num_workers=cfg.num_workers,
                seed=cfg.random_seed,
            )
            try:
                model.set_train_mode_respecting_frozen_bn()
                tr_loss_sum = 0.0
                tr_correct = 0
                tr_total = 0

                for images, targets, _ in train_loader:
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        logits = model(images)
                        loss = criterion(logits, targets)

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=cfg.grad_clip_norm,
                    )
                    scaler.step(optimizer)
                    scaler.update()

                    bs = targets.size(0)
                    tr_loss_sum += float(loss.item()) * bs
                    tr_correct += int((torch.argmax(logits, dim=-1) == targets).sum().item())
                    tr_total += bs

                val_metrics = _evaluate_val_epoch(model, val_loader, criterion, device, use_amp)
                break
            except Exception as exc:
                if device.type == "cuda" and _is_cuda_oom(exc) and batch_size > cfg.min_batch_size:
                    torch.cuda.empty_cache()
                    batch_size = max(cfg.min_batch_size, batch_size // 2)
                    continue
                raise

        scheduler.step()
        epoch_dur = time.perf_counter() - epoch_t0
        gpu_mem_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
            if device.type == "cuda"
            else 0.0
        )
        peak_gpu_mem_mb = max(peak_gpu_mem_mb, gpu_mem_mb)

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        lr_head = float(optimizer.param_groups[0]["lr"])
        lr_backbone = float(optimizer.param_groups[1]["lr"]) if len(optimizer.param_groups) > 1 else 0.0
        param_counts = model.parameter_counts()

        row = {
            "epoch": epoch,
            "stage": current_stage,
            "batch_size": batch_size,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "train_acc": round(tr_acc, 5),
            "val_acc": round(val_metrics["val_acc"], 5),
            "val_macro_f1": round(val_metrics["val_macro_f1"], 5),
            "lr_head": lr_head,
            "lr_backbone": lr_backbone,
            "trainable_parameters": param_counts["trainable_parameters"],
            "epoch_duration_sec": round(epoch_dur, 3),
            "gpu_peak_memory_mb": round(gpu_mem_mb, 2),
        }
        history_rows.append(row)
        pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

        improved = val_metrics["val_macro_f1"] > best_val_f1 + 1e-6
        if improved:
            best_val_f1 = float(val_metrics["val_macro_f1"])
            best_val_acc = float(val_metrics["val_acc"])
            best_epoch = epoch
            if current_stage == 2:
                no_improve_stage2 = 0
            torch.save(
                {
                    "epoch": epoch,
                    "stage": current_stage,
                    "model_state_dict": model.state_dict(),
                    "best_val_macro_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                    "val_loss": val_metrics["val_loss"],
                    "class_mapping": mapping,
                    "model_config": model_cfg_payload,
                },
                best_ckpt_path,
            )
        elif current_stage == 2:
            no_improve_stage2 += 1

        torch.save(
            {
                "epoch": epoch,
                "stage": current_stage,
                "batch_size": batch_size,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_f1": best_val_f1,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "no_improve_stage2": no_improve_stage2,
                "history": history_rows,
            },
            last_ckpt_path,
        )

        print(
            f"[Epoch {epoch:02d}/{cfg.max_total_epochs:02d} S{current_stage}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} val_acc={val_metrics['val_acc']:.4f} "
            f"val_macro_f1={val_metrics['val_macro_f1']:.4f} | "
            f"t={epoch_dur:.2f}s gpu_mem={gpu_mem_mb:.1f}MB"
            + (" *BEST*" if improved else "")
        )

        if current_stage == 2 and no_improve_stage2 >= cfg.early_stopping_patience:
            print(f"Early stopping triggered in Stage 2 at epoch {epoch} (best_epoch={best_epoch}).")
            break

    total_duration = time.perf_counter() - train_start_wall
    return {
        "completed_epochs": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_val_acc": round(best_val_acc, 5),
        "total_training_duration_sec": round(total_duration, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mem_mb, 2),
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "parameter_counts": model.parameter_counts(),
        "best_model_path": str(best_ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
        "history_csv_path": str(history_csv_path),
    }
