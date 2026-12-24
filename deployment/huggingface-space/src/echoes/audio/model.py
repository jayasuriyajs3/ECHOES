"""EfficientNet-B0 single-channel spectrogram classifier with MIL bag aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


@dataclass
class AudioBaselineModelConfig:
    """Architecture and MIL pooling configuration for Phase 4B audio baseline."""

    architecture: str = "efficientnet_b0_audio_mil"
    pretrained_weights: str = "IMAGENET1K_V1"
    input_channels: int = 1
    input_conv_adaptation: str = "sum_rgb_weights_to_1ch"
    num_classes: int = 10
    embedding_dim: int = 1280
    dropout_rate: float = 0.3
    mil_pooling: str = "topk_mean"  # "mean" | "topk_mean"
    topk_fraction: float = 0.5
    unfreeze_last_n_feature_blocks: int = 3


class EfficientNetB0AudioMIL(nn.Module):
    """Single-channel log-mel EfficientNet-B0 classifier with differentiable recording MIL pooling."""

    def __init__(
        self,
        num_classes: int = 10,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        mil_pooling: str = "topk_mean",
        topk_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dropout_rate = float(dropout_rate)
        self.pretrained = bool(pretrained)
        self.mil_pooling = mil_pooling
        self.topk_fraction = float(topk_fraction)

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        # Adapt first Conv2d(3, 32, 3x3) cleanly to Conv2d(1, 32, 3x3) by summing RGB kernels.
        # Mathematically identical to feeding an identical 3-channel grayscale spectrogram [x, x, x].
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.sum(dim=1, keepdim=True))
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        backbone.features[0][0] = new_conv

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding_dim = int(backbone.classifier[1].in_features)
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate, inplace=True),
            nn.Linear(self.embedding_dim, self.num_classes),
        )
        self.frozen_feature_block_indices: set[int] = set()

    def freeze_backbone(self) -> None:
        """Stage 1: freeze convolutional backbone and train classification head only."""
        for p in self.features.parameters():
            p.requires_grad = False
        for p in self.classifier.parameters():
            p.requires_grad = True
        self.frozen_feature_block_indices = set(range(len(self.features)))

    def unfreeze_last_blocks(self, n_blocks: int = 3, unfreeze_input_stem: bool = True) -> list[int]:
        """Stage 2: unfreeze last `n_blocks` feature blocks (and optional adapted stem conv)."""
        total = len(self.features)
        n_blocks = max(0, min(int(n_blocks), total))
        unfreeze_start = total - n_blocks

        frozen: set[int] = set()
        unfrozen: list[int] = []
        for idx, block in enumerate(self.features):
            trainable = (idx >= unfreeze_start) or (unfreeze_input_stem and idx == 0)
            for p in block.parameters():
                p.requires_grad = trainable
            if trainable:
                unfrozen.append(idx)
            else:
                frozen.add(idx)

        for p in self.classifier.parameters():
            p.requires_grad = True
        self.frozen_feature_block_indices = frozen
        return unfrozen

    def set_train_mode_respecting_frozen_bn(self) -> None:
        """Preserve pretrained BatchNorm running statistics during small-batch Stage 2 fine-tuning."""
        self.train()
        for idx in self.frozen_feature_block_indices:
            self.features[idx].eval()
        for mod in self.features.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": int(total), "trainable_parameters": int(trainable)}

    def extract_segment_embeddings(self, x_seg: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        """Extract 1280-D embeddings for flat segment batch [N, 1, n_mels, n_frames]."""
        feats = self.features(x_seg)
        pooled = self.avgpool(feats)
        emb = torch.flatten(pooled, 1)
        if normalize:
            emb = F.normalize(emb, p=2, dim=-1)
        return emb

    def forward_segments(self, x_seg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute segment-level logits [N, C] and embeddings [N, 1280]."""
        emb = self.extract_segment_embeddings(x_seg, normalize=False)
        logits = self.classifier(emb)
        return logits, emb

    def aggregate_bag(
        self,
        seg_logits: torch.Tensor,
        seg_embeddings: torch.Tensor,
        bag_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate segment predictions and embeddings into recording-level MIL outputs.

        Args:
            seg_logits: [B, K, C]
            seg_embeddings: [B, K, D]
            bag_mask: [B, K] boolean mask (True for genuine segments, False for padding)
        """
        bs, k_max, n_cls = seg_logits.shape
        if bag_mask is None:
            bag_mask = torch.ones((bs, k_max), dtype=torch.bool, device=seg_logits.device)

        rec_logits_list: list[torch.Tensor] = []
        rec_emb_list: list[torch.Tensor] = []

        for b in range(bs):
            valid_idx = torch.nonzero(bag_mask[b], as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                valid_idx = torch.zeros(1, dtype=torch.long, device=seg_logits.device)
            b_logits = seg_logits[b, valid_idx]  # [M, C]
            b_embs = seg_embeddings[b, valid_idx]  # [M, D]
            m = b_logits.shape[0]

            if self.mil_pooling == "mean" or m == 1:
                rec_logits_list.append(b_logits.mean(dim=0))
                rec_emb_list.append(b_embs.mean(dim=0))
            elif self.mil_pooling == "topk_mean":
                k_sel = max(1, min(m, int(math.ceil(m * self.topk_fraction))))
                # Select top-k segments per class logit for weakly-labeled call presence
                top_vals, _ = torch.topk(b_logits, k=k_sel, dim=0)
                rec_logits_list.append(top_vals.mean(dim=0))
                # Recording embedding via energy/confidence-weighted attention over segments
                seg_conf = torch.softmax(b_logits, dim=-1).max(dim=-1).values
                w = seg_conf / torch.clamp(seg_conf.sum(), min=1e-8)
                rec_emb_list.append((b_embs * w.unsqueeze(-1)).sum(dim=0))
            else:
                raise ValueError(f"Unsupported mil_pooling: {self.mil_pooling}")

        return torch.stack(rec_logits_list, dim=0), torch.stack(rec_emb_list, dim=0)

    def forward_bag(
        self,
        bags: torch.Tensor,
        bag_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward pass on recording bags [B, K, 1, F, T].

        Returns:
            rec_logits [B, C], rec_embeddings [B, D], seg_logits [B, K, C]
        """
        bs, k_max, c, h, w = bags.shape
        flat = bags.view(bs * k_max, c, h, w)
        flat_logits, flat_emb = self.forward_segments(flat)
        seg_logits = flat_logits.view(bs, k_max, self.num_classes)
        seg_embs = flat_emb.view(bs, k_max, self.embedding_dim)
        rec_logits, rec_embs = self.aggregate_bag(seg_logits, seg_embs, bag_mask=bag_mask)
        return rec_logits, rec_embs, seg_logits

    def forward(
        self,
        x: torch.Tensor,
        bag_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Accept either [B, K, 1, F, T] bags or [B, 1, F, T] single segments."""
        if x.ndim == 5:
            rec_logits, _, _ = self.forward_bag(x, bag_mask=bag_mask)
            return rec_logits
        seg_logits, _ = self.forward_segments(x)
        return seg_logits

    @torch.inference_mode()
    def predict_recording_probabilities(
        self,
        bags: torch.Tensor,
        bag_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (rec_probs [B, C], seg_probs [B, K, C], rec_embeddings [B, D])."""
        was_training = self.training
        self.eval()
        try:
            rec_logits, rec_embs, seg_logits = self.forward_bag(bags, bag_mask=bag_mask)
            return (
                torch.softmax(rec_logits, dim=-1),
                torch.softmax(seg_logits, dim=-1),
                rec_embs,
            )
        finally:
            if was_training:
                self.set_train_mode_respecting_frozen_bn()

    def to_config_dict(self) -> dict[str, Any]:
        return asdict(
            AudioBaselineModelConfig(
                architecture="efficientnet_b0_audio_mil",
                pretrained_weights="IMAGENET1K_V1" if self.pretrained else "NONE",
                num_classes=self.num_classes,
                embedding_dim=self.embedding_dim,
                dropout_rate=self.dropout_rate,
                mil_pooling=self.mil_pooling,
                topk_fraction=self.topk_fraction,
            )
        )
