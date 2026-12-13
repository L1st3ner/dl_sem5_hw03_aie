from __future__ import annotations

import torch
import torch.nn as nn

from modules.embeddings import LearnablePositionalEmbedding
from modules.transformer import TransformerEncoderBlock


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
            in_channels, d_model, kernel_size=patch_size, stride=patch_size, padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:


        height, width = x.shape[-2:]
        height_remainder = height % self.patch_size
        width_remainder = width % self.patch_size
        if height_remainder or width_remainder:
            raise ValueError(
                f"Image size (H={height}, W={width}) must be divisible by "
                f"patch_size={self.patch_size}; remainders: "
                f"H % patch_size={height_remainder}, W % patch_size={width_remainder}"
            )
        return self.proj(x).flatten(2).transpose(1, 2)
