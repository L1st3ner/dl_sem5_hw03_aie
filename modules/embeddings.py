"""Раздел 1b. Эмбеддинги: позиционное кодирование, collate, pipeline.

Функции и классы:
    sinusoidal_positional_encoding — фиксированное PE (задание 1.3a).
    LearnablePositionalEmbedding   — обучаемое PE (задание 1.3b).
    collate_fn                     — сборка батча с паддингом (задание 1.4).
    TokenEmbeddingPipeline         — входной блок Transformer (задание 1.5).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ======================================================================
# Задание 1.3a. Синусоидальное позиционное кодирование
# ======================================================================

def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    if d_model < 1:
        raise ValueError("d_model must be >= 1")

    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)  # (N, 1)
    # индексы пар: 0, 2, 4, ... < d_model
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )  # (ceil(d_model/2),)

    angles = positions * div_term  # (N, ceil(d_model/2))

    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)
    n_cos = d_model // 2
    pe[:, 1::2] = torch.cos(angles[:, :n_cos])
    return pe


# ======================================================================
# Задание 1.3b. Обучаемое позиционное кодирование
# ======================================================================

class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1:
            raise ValueError("max_len must be >= 1")
        if d_model < 1:
            raise ValueError("d_model must be >= 1")
        self.max_len = max_len
        self.d_model = d_model
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds max_len ({self.max_len})"
            )
        positions = torch.arange(seq_len, device=x.device)
        return x + self.pos_embedding(positions).unsqueeze(0)


# ======================================================================
# Задание 1.4. Collate-функция
# ======================================================================

def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must be non-empty")

    batch_size = len(sequences)
    max_len = max((len(s) for s in sequences), default=0)

    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for i, seq in enumerate(sequences):
        n = len(seq)
        if n:
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :n] = True

    return input_ids, attention_mask

# ======================================================================
# Задание 1.5. Входной эмбеддинг-пайплайн
# ======================================================================

class TokenEmbeddingPipeline(nn.Module):
    _VALID_PE_TYPES = ("sinusoidal", "learnable")

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int,
        pos_encoding: str = "sinusoidal",
        dropout: float = 0.1,
        layer_norm: bool = True,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(
                f"pos_encoding must be one of {self._VALID_PE_TYPES}, "
                f"got {pos_encoding!r}"
            )

        self.d_model = d_model
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.pos_encoding = pos_encoding

        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=pad_idx
        )

        if pos_encoding == "sinusoidal":
            pe = sinusoidal_positional_encoding(max_len, d_model)
            self.register_buffer("pos_pe", pe, persistent=False)
            self.learnable_pe = None
        else:
            self.pos_pe = None
            self.learnable_pe = LearnablePositionalEmbedding(max_len, d_model)

        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds max_len ({self.max_len})"
            )

        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)

        if self.pos_encoding == "sinusoidal":
            x = x + self.pos_pe[:seq_len].unsqueeze(0)
        else:
            x = self.learnable_pe(x)

        x = self.layer_norm(x)
        x = self.dropout(x)
        return x