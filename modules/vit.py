from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, patch_size: int, d_model: int) -> None:
        super().__init__()

        if min(in_channels, patch_size, d_model) < 1:
            raise ValueError("in_channels, patch_size and d_model must be positive")

        self.in_channels = in_channels
        self.patch_size = patch_size
        self.d_model = d_model
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        remainder_h, remainder_w = height % self.patch_size, width % self.patch_size

        if remainder_h or remainder_w:
            raise ValueError(
                f"Image H={height}, W={width} is not divisible by patch_size={self.patch_size}. "
                f"remainders: H={remainder_h}, W={remainder_w}"
            )

        return self.proj(x).flatten(2).transpose(1, 2)
