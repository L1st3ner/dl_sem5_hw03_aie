from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F



def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0)
    return torch.matmul(weights, value), weights



class MultiHeadAttention(nn.Module):

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if num_heads < 1 or d_model < 1 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by a positive num_heads")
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
        q = self.w_q(query).reshape(batch_size, query_length, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).reshape(batch_size, key.size(1), self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).reshape(batch_size, value.size(1), self.num_heads, self.d_k).transpose(1, 2)
        head_mask = mask.unsqueeze(1) if mask is not None and mask.ndim == 3 else mask
        output, _ = scaled_dot_product_attention(q, k, v, head_mask)
        output = output.transpose(1, 2).reshape(batch_size, query_length, self.d_model)
        return self.w_o(output)
