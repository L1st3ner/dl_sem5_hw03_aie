"""Разделы 1.3–1.5: позиционные кодировки, padding и входные эмбеддинги."""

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
    """Возвращает синусоидальную матрицу ``(max_len, d_model)``, float32.

    Чётные координаты содержат sin, нечётные — cos; нечётный ``d_model``
    поддерживается. Вычисление векторизовано. Неположительные размеры
    вызывают ``ValueError``.
    """
    if max_len < 1 or d_model < 1:
        raise ValueError(f"max_len and d_model must be >= 1, got {max_len}, {d_model}")
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    angles = positions * frequencies
    encoding = torch.empty(max_len, d_model, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles[:, :d_model // 2])
    return encoding
# ======================================================================
# Задание 1.3b. Обучаемое позиционное кодирование
# ======================================================================

class LearnablePositionalEmbedding(nn.Module):
    """Обучаемая матрица позиций ``(max_len, d_model)``."""
    def __init__(self, max_len: int, d_model: int) -> None:
        """Создаёт параметр позиций; неположительные размеры вызывают ``ValueError``."""
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError(f"max_len and d_model must be >= 1, got {max_len}, {d_model}")
        self.max_len = max_len
        self.pe = nn.Parameter(torch.randn(max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прибавляет позиции к ``x`` формы ``(B, L, D)``.

        При ``L > max_len`` возникает ``ValueError``.
        """
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_len={self.max_len}")
        return x + self.pe[:seq_len]
# ======================================================================
# Задание 1.4. Collate-функция
# ======================================================================

def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Собирает ``input_ids`` (long) и ``attention_mask`` (bool) формы ``(B, L)``.

    ``L`` — максимальная длина в батче. Маска определяется длинами:
    ``True`` для исходных токенов, ``False`` для добавленного padding.
    Пустые последовательности допустимы; пустой список вызывает ``ValueError``.
    """
    if not sequences:
        raise ValueError("sequences must contain at least one sequence")
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    max_len = int(lengths.max())
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    attention_mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
    return input_ids, attention_mask
# ======================================================================
# Задание 1.5. Входной эмбеддинг-пайплайн
# ======================================================================

class TokenEmbeddingPipeline(nn.Module):
    """Token embedding → масштаб sqrt(d_model) → позиции → LayerNorm → dropout.

    Синусоидальные позиции хранятся в непостоянном буфере;
    обучаемые — в ``LearnablePositionalEmbedding``.
    """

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
        """Создаёт эмбеддинги, позиционную кодировку, нормализацию и dropout.

        ``pos_encoding`` принимает ``sinusoidal`` или ``learnable``.
        При отключённой нормализации используется ``nn.Identity``.
        """
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"Unknown pos_encoding {pos_encoding!r}")
        if max_len < 1 or d_model < 1:
            raise ValueError(f"max_len and d_model must be >= 1, got {max_len}, {d_model}")
        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            self.register_buffer(
                "pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False
            )
        else:
            self.pos_embedding = LearnablePositionalEmbedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Преобразует id ``(B, L)`` в эмбеддинги ``(B, L, d_model)``.

        При превышении ``max_len`` возникает ``ValueError``.
        """
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_len={self.max_len}")
        hidden = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        if self.pos_encoding == "sinusoidal":
            hidden = hidden + self.pe[:seq_len]
        else:
            hidden = self.pos_embedding(hidden)
        return self.dropout(self.norm(hidden))
