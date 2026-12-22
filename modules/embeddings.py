from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Возвращает синусоидальное кодирование формы (max_len, d_model)."""
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len и d_model должны быть положительными")

    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
    angles = positions * frequencies
    encoding = torch.empty(max_len, d_model, dtype=angles.dtype)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, : d_model // 2].cos()
    return encoding


class LearnablePositionalEmbedding(nn.Module):
    """Добавляет обучаемый вектор для каждой позиции последовательности."""

    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len и d_model должны быть положительными")
        self.max_len = max_len
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(-2)
        if seq_len > self.max_len:
            raise ValueError(f"Длина последовательности {seq_len} превышает max_len")
        return x + self.embedding.weight[:seq_len].to(dtype=x.dtype)


def collate_fn(
    sequences: Sequence[Sequence[int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Дополняет последовательности справа и строит маску по исходным длинам."""
    if not sequences:
        raise ValueError("Батч должен содержать минимум одну последовательность")

    tokens = [torch.as_tensor(sequence, dtype=torch.long) for sequence in sequences]
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    attention_mask = torch.arange(input_ids.size(1)) < lengths.unsqueeze(1)
    return input_ids, attention_mask


class TokenEmbeddingPipeline(nn.Module):
    """Масштабирует эмбеддинги токенов и добавляет информацию о позиции."""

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
        self.max_len = max_len
        self.scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)

        if pos_encoding == "sinusoidal":
            encoding = sinusoidal_positional_encoding(max_len, d_model)
            self.register_buffer("position_encoding", encoding, persistent=False)
            self.learnable_positions = None
        elif pos_encoding == "learnable":
            self.learnable_positions = LearnablePositionalEmbedding(max_len, d_model)
        else:
            raise ValueError(f"Неизвестный тип позиционного кодирования: {pos_encoding!r}")

        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    @property
    def token_embedding(self) -> nn.Embedding:
        return self.embedding

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Длина последовательности {seq_len} превышает max_len")
        hidden = self.token_embedding(input_ids) * self.scale
        if self.learnable_positions is None:
            hidden = hidden + self.position_encoding[:seq_len].to(dtype=hidden.dtype)
        else:
            hidden = self.learnable_positions(hidden)
        return self.dropout(self.norm(hidden))
