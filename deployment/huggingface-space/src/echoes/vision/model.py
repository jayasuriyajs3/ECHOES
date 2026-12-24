"""EfficientNet-B0 closed-set bird classifier with penultimate embedding extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights


@dataclass
class ImageBaselineModelConfig:
    """Architecture and transfer learning configuration for EfficientNet-B0."""

    architecture: str = "efficientnet_b0"
    pretrained_weights: str = "IMAGENET1K_V1"
    num_classes: int = 10
    embedding_dim: int = 1280
    dropout_rate: float = 0.3
    unfreeze_last_n_feature_blocks: int = 3


class EfficientNetB0Classifier(nn.Module):
    """EfficientNet-B0 10-class bird classifier preserving 1280-D visual embeddings."""

    def __init__(
        self,
        num_classes: int = 10,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dropout_rate = float(dropout_rate)
        self.pretrained = bool(pretrained)

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding_dim = int(backbone.classifier[1].in_features)
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate, inplace=True),
            nn.Linear(self.embedding_dim, self.num_classes),
        )
        self.frozen_feature_block_indices: set[int] = set()

    def freeze_backbone(self) -> None:
        """Freeze entire EfficientNet feature extractor (Stage 1: train head only)."""
        for param in self.features.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True
        self.frozen_feature_block_indices = set(range(len(self.features)))

    def unfreeze_last_blocks(self, n_blocks: int = 3) -> list[int]:
        """Unfreeze the final `n_blocks` modules of self.features while keeping earlier blocks frozen."""
        total = len(self.features)
        n_blocks = max(0, min(int(n_blocks), total))
        unfreeze_start = total - n_blocks

        frozen_indices: set[int] = set()
        unfrozen_indices: list[int] = []
        for idx, block in enumerate(self.features):
            trainable = idx >= unfreeze_start
            for param in block.parameters():
                param.requires_grad = trainable
            if trainable:
                unfrozen_indices.append(idx)
            else:
                frozen_indices.add(idx)

        for param in self.classifier.parameters():
            param.requires_grad = True
        self.frozen_feature_block_indices = frozen_indices
        return unfrozen_indices

    def set_train_mode_respecting_frozen_bn(self) -> None:
        """Set model to train mode while keeping frozen blocks and all backbone BatchNorm2d in eval mode.

        Preserves pretrained ImageNet BatchNorm running statistics for small-batch transfer learning
        so Stage 2 unfreezing does not suffer covariate-shift spikes.
        """
        self.train()
        for idx in self.frozen_feature_block_indices:
            self.features[idx].eval()
        for mod in self.features.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()

    def parameter_counts(self) -> dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": int(total), "trainable_parameters": int(trainable)}

    def extract_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate 1280-D visual embeddings before dropout/linear head."""
        feats = self.features(x)
        pooled = self.avgpool(feats)
        return torch.flatten(pooled, 1)

    def forward_with_embeddings(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, num_classes], embeddings [B, 1280])."""
        emb = self.extract_embeddings(x)
        logits = self.classifier(emb)
        return logits, emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return closed-set classification logits [B, num_classes]."""
        logits, _ = self.forward_with_embeddings(x)
        return logits

    @torch.inference_mode()
    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalized softmax probabilities [B, num_classes]."""
        was_training = self.training
        self.eval()
        try:
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)
        finally:
            if was_training:
                self.set_train_mode_respecting_frozen_bn()

    def to_config_dict(self) -> dict[str, Any]:
        return asdict(
            ImageBaselineModelConfig(
                architecture="efficientnet_b0",
                pretrained_weights="IMAGENET1K_V1" if self.pretrained else "NONE",
                num_classes=self.num_classes,
                embedding_dim=self.embedding_dim,
                dropout_rate=self.dropout_rate,
            )
        )
