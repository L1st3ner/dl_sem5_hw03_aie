"""Раздел 2: scaled dot-product attention и многоголовое внимание."""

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
    """Возвращает ``(softmax(QKᵀ / sqrt(d_k)) @ V, weights)``.

    Поддерживаются произвольные ведущие измерения. Булева маска
    транслируется к матрице attention: ``True`` разрешает позицию,
    ``False`` заменяет её логит на минимальное значение dtype до softmax.
    Формы выходов: ``(..., Lq, dv)`` и ``(..., Lq, Lk)``.
    """
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, value), weights
# ======================================================================
# Задание 2.2. Multi-Head Attention
# ======================================================================

class MultiHeadAttention(nn.Module):
    """Многоголовое self-/cross-attention с четырьмя линейными проекциями.

    ``d_model`` должен делиться на ``num_heads``. Все проекции содержат bias.
    """

    def __init__(self, d_model: int, num_heads: int) -> None:
        """Создаёт проекции Q, K, V и выхода, сохраняет размерность головы."""
        super().__init__()
        if num_heads < 1 or d_model < 1 or d_model % num_heads:
            raise ValueError(f"d_model={d_model} must be positive and divisible by num_heads={num_heads}")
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
        """Преобразует Q/K/V ``(B, L, D)`` в выход ``(B, Lq, D)``.

        Разделение и сборка голов выполняются через reshape и transpose.
        Маска ``(B, 1, Lk)`` либо ``(B, Lq, Lk)`` расширяется осью голов.
        Вычисление внимания делегируется ``scaled_dot_product_attention``.
        """
        batch_size, query_len = query.shape[:2]
        q = self.w_q(query).reshape(batch_size, query_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).reshape(batch_size, key.size(1), self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).reshape(batch_size, value.size(1), self.num_heads, self.d_k).transpose(1, 2)
        if mask is not None:
            mask = mask.unsqueeze(1)
        output, _ = scaled_dot_product_attention(q, k, v, mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, query_len, self.d_model)
        return self.w_o(output)
