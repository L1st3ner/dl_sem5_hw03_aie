"""Transformer encoder building blocks (pre-norm architecture).

Implements:
    - TransformerEncoderBlock: single pre-norm block (MHA + FFN + residuals).
    - TransformerEncoder: full encoder (embedding + N blocks + final LayerNorm).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.attention import MultiHeadAttention
from modules.embeddings import TokenEmbeddingPipeline


# ======================================================================
# Задание 3.1. Transformer Encoder Block
# ======================================================================

class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Self-attention подблок
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.dropout1 = nn.Dropout(dropout)

        # Feed-forward подблок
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
        # 1. Self-attention (pre-norm)
        residual = x
        x_norm = self.norm1(x)
        attn_out = self.self_attn(x_norm, x_norm, x_norm, mask=mask)
        x = residual + self.dropout1(attn_out)

        # 2. Feed-forward (pre-norm)
        residual = x
        x_norm = self.norm2(x)
        ffn_out = self.linear1(x_norm)
        ffn_out = self.gelu(ffn_out)
        ffn_out = self.dropout2(ffn_out)
        ffn_out = self.linear2(ffn_out)
        ffn_out = self.dropout3(ffn_out)
        x = residual + ffn_out

        return x


# ======================================================================
# Задание 3.2. Transformer Encoder
# ======================================================================

class TransformerEncoder(nn.Module):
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
        super().__init__()

        self.embedding = TokenEmbeddingPipeline(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
            pos_encoding="sinusoidal",
            dropout=dropout,
            layer_norm=True,
            pad_idx=pad_idx,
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
        x = self.embedding(input_ids)

        if attention_mask is not None and attention_mask.dim() == 2:
            attention_mask = attention_mask.unsqueeze(1)

        for layer in self.layers:
            x = layer(x, attention_mask)

        return self.final_norm(x)