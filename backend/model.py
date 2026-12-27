"""Custom PyTorch Siamese CNN architecture and Contrastive Loss for signatures.

Input shape : (B, 1, 150, 220) float32 in [0.0, 1.0] (white ink on black)
Output shape: L2-normalized embedding vector of shape (B, embedding_dim)
              so pairwise Euclidean distance lies in [0.0, 2.0].
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseNetwork(nn.Module):
    """Shared-weight Convolutional Neural Network for signature embedding."""

    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

        self.features = nn.Sequential(
            # Block 1: (1, 150, 220) -> (32, 75, 110)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (32, 75, 110) -> (64, 37, 55)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: (64, 37, 55) -> (128, 18, 27)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 4: (128, 18, 27) -> (256, 4, 6)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 6)),
        )

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, embedding_dim),
        )

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of signature tensors into L2-normalized embeddings."""
        feat = self.features(x)
        emb = self.projection(feat)
        return F.normalize(emb, p=2, dim=1)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute embeddings for a pair of signature batches."""
        emb1 = self.forward_once(x1)
        emb2 = self.forward_once(x2)
        return emb1, emb2

    @staticmethod
    def compute_distance(
        emb1: torch.Tensor,
        emb2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Euclidean distance between paired embeddings."""
        return F.pairwise_distance(emb1, emb2, eps=1e-6)


class ContrastiveLoss(nn.Module):
    """Contrastive loss for Siamese network training.

    Label convention:
      - label = 1.0 : genuine / same-writer pair (pulls distance toward 0)
      - label = 0.0 : forged / different-writer pair (pushes distance >= margin)
    """

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = float(margin)

    def forward(
        self,
        emb1: torch.Tensor,
        emb2: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        dist = F.pairwise_distance(emb1, emb2, eps=1e-6)
        label = label.float().view(-1)
        pos_loss = label * dist.pow(2)
        neg_loss = (1.0 - label) * torch.clamp(self.margin - dist, min=0.0).pow(2)
        return torch.mean(pos_loss + neg_loss)
