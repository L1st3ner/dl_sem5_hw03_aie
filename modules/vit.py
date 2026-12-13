"""Vision Transformer (ViT) for image classification.

Implements:
    - PatchEmbedding: image → sequence of patch embeddings via Conv2d.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ======================================================================
# Задание 4.1. Patch Embedding
# ======================================================================

class PatchEmbedding(nn.Module):
    """Преобразует изображение в последовательность патч-эмбеддингов.

    Изображение делится на непересекающиеся патчи свёрткой с
    ``kernel_size = stride = patch_size``. Свёртка одновременно проецирует
    каждый патч в пространство размерности ``d_model``.
    """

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
        """Возвращает последовательность патч-эмбеддингов формы (B, N, D)."""
        _, _, height, width = x.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Image size ({height}, {width}) must be divisible by "
                f"patch_size={self.patch_size}; remainders: "
                f"({height % self.patch_size}, {width % self.patch_size})"
            )

        x = self.proj(x)
        x = x.flatten(2)
        return x.transpose(1, 2)