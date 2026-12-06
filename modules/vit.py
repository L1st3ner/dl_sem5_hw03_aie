"""Vision Transformer (ViT) for image classification.

Implements:
    - PatchEmbedding: image → sequence of patch embeddings via Conv2d.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.embeddings import LearnablePositionalEmbedding
from modules.transformer import TransformerEncoderBlock


# ======================================================================
# Задание 4.1. Patch Embedding
# ======================================================================

class PatchEmbedding(nn.Module):
    def __init__(
        self,
        in_channels: int,
        patch_size: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.d_model = d_model

        self.proj = nn.Conv2d(
            in_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        P = self.patch_size

        if H % P != 0 or W % P != 0:
            raise ValueError(
                f"Image size ({H}x{W}) must be divisible by patch_size ({P}): "
                f"H % P = {H % P}, W % P = {W % P}"
            )

        x = self.proj(x)            # (B, d_model, H/P, W/P)
        x = x.flatten(2)            # (B, d_model, N)
        x = x.transpose(1, 2)       # (B, N, d_model)
        return x