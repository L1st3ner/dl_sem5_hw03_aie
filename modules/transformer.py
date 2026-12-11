"""Раздел 3: pre-norm блок и полный Transformer encoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.attention import MultiHeadAttention
from modules.embeddings import TokenEmbeddingPipeline
# ======================================================================
# Задание 3.1. Transformer Encoder Block
# ======================================================================

class TransformerEncoderBlock(nn.Module):
    """Pre-norm encoder-блок с residual-связями в attention и FFN.

    FFN: Linear → GELU → Dropout → Linear → Dropout.
    Третий dropout применяется после attention перед residual-сложением.
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        """Создаёт две LayerNorm, multi-head attention и FFN с тремя dropout."""
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Обрабатывает ``x`` формы ``(B, L, d_model)`` с сохранением формы.

        LayerNorm применяется перед каждым подблоком. Маска передаётся
        в multi-head attention без изменения.
        """
        normalized = self.norm1(x)
        x = x + self.dropout1(self.self_attn(normalized, normalized, normalized, mask=mask))
        hidden = self.linear1(self.norm2(x))
        hidden = self.dropout2(self.gelu(hidden))
        return x + self.dropout3(self.linear2(hidden))
# ======================================================================
# Задание 3.2. Transformer Encoder
# ======================================================================

class TransformerEncoder(nn.Module):
    """TokenEmbeddingPipeline → стек pre-norm блоков → финальная LayerNorm."""
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_len: int,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ) -> None:
        """Создаёт синусоидальные эмбеддинги, ModuleList блоков и финальную нормализацию."""
        super().__init__()
        self.embedding = TokenEmbeddingPipeline(
            vocab_size, d_model, max_len, pos_encoding="sinusoidal",
            dropout=dropout, layer_norm=True, pad_idx=pad_idx,
        )
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Кодирует id ``(B, L)`` в скрытые состояния ``(B, L, d_model)``.

        Двумерная маска расширяется до ``(B, 1, L)`` и одинакова для всех
        блоков. При ``attention_mask=None`` внимание не маскируется.
        """
        hidden = self.embedding(input_ids)
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask.unsqueeze(1)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        return self.final_norm(hidden)
