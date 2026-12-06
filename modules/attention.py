"""Раздел 2. Механизм внимания (Attention).

Функции и классы:
    scaled_dot_product_attention — ядро attention из "Attention Is All You Need"
                                   (задание 2.1).
    MultiHeadAttention           — многоголовое внимание (задание 2.2).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Задание 2.1. Scaled Dot-Product Attention
# ======================================================================

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = query.size(-1)

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        if mask.shape[-2] == 1:
            while mask.dim() < scores.dim():
                mask = mask.unsqueeze(-2)
        else:
            while mask.dim() < scores.dim():
                mask = mask.unsqueeze(-3)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

    weights = F.softmax(scores, dim=-1)
    output = torch.matmul(weights, value)
    return output, weights

# ======================================================================
# Задание 2.2. Multi-Head Attention
# ======================================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=True)
        self.w_k = nn.Linear(d_model, d_model, bias=True)
        self.w_v = nn.Linear(d_model, d_model, bias=True)
        self.w_o = nn.Linear(d_model, d_model, bias=True)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L_q, _ = query.shape

        q = self.w_q(query)
        k = self.w_k(key)
        v = self.w_v(value)

        q = q.view(B, L_q, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)

        out, _ = scaled_dot_product_attention(q, k, v, mask)

        out = out.transpose(1, 2).contiguous().view(B, L_q, self.d_model)
        return self.w_o(out)