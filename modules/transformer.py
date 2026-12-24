from __future__ import annotations

import torch
import torch.nn as nn

from modules.attention import MultiHeadAttention
from modules.embeddings import TokenEmbeddingPipeline


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        normalized = self.norm1(x)
        x = x + self.dropout(self.attention(normalized, normalized, normalized, mask))

        return x + self.ffn(self.norm2(x))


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
            vocab_size,
            d_model,
            max_len,
            pos_encoding="sinusoidal",
            dropout=dropout,
            layer_norm=True,
            pad_idx=pad_idx,
        )
        self.layers = nn.ModuleList(
            TransformerEncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.embedding(input_ids)
        mask = attention_mask

        if mask is not None and mask.ndim == 2:
            mask = mask.unsqueeze(1)

        for layer in self.layers:
            x = layer(x, mask)

        return self.final_norm(x)
