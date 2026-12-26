from __future__ import annotations

import math

import torch
from torch import nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0)
    return torch.matmul(weights, value), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be divisible by a positive num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, query_length, _ = query.shape
        projected_query = self.w_q(query).unflatten(-1, (self.num_heads, self.d_k)).transpose(1, 2)
        projected_key = self.w_k(key).unflatten(-1, (self.num_heads, self.d_k)).transpose(1, 2)
        projected_value = self.w_v(value).unflatten(-1, (self.num_heads, self.d_k)).transpose(1, 2)
        head_mask = mask.unsqueeze(1) if mask is not None and mask.ndim == 3 else mask
        attended, _ = scaled_dot_product_attention(
            projected_query, projected_key, projected_value, head_mask
        )
        merged = attended.transpose(1, 2).reshape(batch_size, query_length, self.d_model)
        return self.w_o(merged)
