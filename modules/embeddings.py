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
    """Вычисляет синусоидальное позиционное кодирование.

    Формулы:
        PE(p, 2k)     = sin(p / 10000^(2k / d_model))
        PE(p, 2k + 1) = cos(p / 10000^(2k / d_model))

    где *p* — позиция (0, 1, …, max_len − 1), *k* — индекс измерения.

    **Важно:** вычисление должно быть полностью векторизовано средствами
    ``torch``. Циклы по позициям или координатам запрещены.

    Args:
        max_len: Максимальная длина последовательности.
        d_model: Размерность эмбеддинга.

    Returns:
        Тензор формы ``(max_len, d_model)`` с ``dtype=torch.float32``.

    Raises:
        ValueError: Если ``max_len < 1`` или ``d_model < 1``.
    """
    if max_len < 1:
        raise ValueError("max_len must be greater or equal to 1")
    if d_model < 1:
        raise ValueError("d_model must be greater or equal to 1")

    pos_emb = torch.zeros((max_len, d_model), dtype=torch.torch.float32)

    position = torch.arange(0, max_len, dtype=torch.torch.float32)
    ks = torch.arange(0, d_model, 2, dtype=torch.torch.float32)
    denom = 1 / 10_000 ** (ks / d_model)

    prod = position[:, None] @ denom[None, :]
    pos_emb[:, 0::2] = torch.sin(prod)
    if d_model % 2 != 0:
        pos_emb[:, 1::2] = torch.cos(prod[:, :-1])
    else:
        pos_emb[:, 1::2] = torch.cos(prod)

    return pos_emb


# ======================================================================
# Задание 1.3b. Обучаемое позиционное кодирование
# ======================================================================

class LearnablePositionalEmbedding(nn.Module):
    """Обучаемое позиционное кодирование.

    Хранит матрицу эмбеддингов позиций ``(max_len, d_model)`` как
    обучаемый параметр (``nn.Parameter`` или ``nn.Embedding``).
    В ``forward`` прибавляет позиционные эмбеддинги для позиций
    0, 1, …, seq_len − 1 к входному тензору.

    Args:
        max_len: Максимальная длина последовательности.
        d_model: Размерность эмбеддинга.

    Raises:
        ValueError: Если ``max_len < 1`` или ``d_model < 1``.
    """

    def __init__(self, max_len: int, d_model: int) -> None:
        """Инициализирует обучаемую матрицу позиционных эмбеддингов.

        Не забудьте вызвать ``super().__init__()``.

        Args:
            max_len: Максимальная длина последовательности.
            d_model: Размерность эмбеддинга.
        """
        if max_len < 1:
            raise ValueError("max_len must be greater or equal to 1")
        if d_model < 1:
            raise ValueError("d_model must be greater or equal to 1")

        super().__init__()
        self.max_len = max_len
        self.pos_emb = nn.Parameter(sinusoidal_positional_encoding(max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прибавляет позиционные эмбеддинги к входному тензору.

        Args:
            x: Тензор формы ``(batch_size, seq_len, d_model)``.

        Returns:
            Тензор той же формы — ``x + positional_embeddings``.

        Raises:
            ValueError: Если ``seq_len > max_len``.
        """
        _, seq_len, _ = x.shape
        if seq_len > self.max_len:
            raise ValueError(
                "x's shape must have seq_len less than max_len for pos emb!"
            )

        return x + self.pos_emb[:seq_len, :]


# ======================================================================
# Задание 1.4. Collate-функция
# ======================================================================

def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Собирает батч из последовательностей разной длины с паддингом.

    Все последовательности паддятся до длины наибольшей в батче.
    Паддинг заполняется значением ``pad_id``.

    Args:
        sequences: Список последовательностей (списков целых чисел)
            разной длины.
        pad_id: Идентификатор паддинг-токена (по умолчанию 0).

    Returns:
        Кортеж ``(input_ids, attention_mask)``:
            - ``input_ids``: ``(batch_size, max_len)``, ``dtype=torch.long``.
            - ``attention_mask``: ``(batch_size, max_len)``, ``dtype=torch.bool``.
              ``True`` для реальных токенов, ``False`` для паддинга.

    Raises:
        ValueError: Если ``sequences`` пуст.
    """
    if not sequences:
        raise ValueError("sequences is empty!")

    batch_size = len(sequences)
    max_len = max([len(seq) for seq in sequences])

    input_ids = torch.ones((batch_size, max_len), dtype=torch.long) * pad_id
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for i, seq in enumerate(sequences):
        len_seq = len(seq)
        if len_seq > 0:
            input_ids[i, :len_seq] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :len_seq] = True

    return input_ids, attention_mask


# ======================================================================
# Задание 1.5. Входной эмбеддинг-пайплайн
# ======================================================================

class TokenEmbeddingPipeline(nn.Module):
    """Входной блок Transformer encoder.

    Объединяет в ``forward`` следующие шаги:
        1. Token-эмбеддинг (``nn.Embedding`` с ``padding_idx``).
        2. Масштабирование на ``sqrt(d_model)`` (стандарт из
           *Attention Is All You Need*).
        3. Позиционное кодирование (синусоидальное или обучаемое).
        4. Layer Normalization (опционально).
        5. Dropout.

    Атрибуты класса:
        _VALID_PE_TYPES: Допустимые значения ``pos_encoding``.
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
        """Инициализирует все компоненты пайплайна.

        Подсказки:
            - Token-эмбеддинг:
              ``nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)``.
            - Синусоидальное PE: вычислите через
              ``sinusoidal_positional_encoding`` и зарегистрируйте как
              буфер (``register_buffer``, ``persistent=False``) —
              он не обучается, но перемещается с ``.to(device)``.
            - Обучаемое PE: создайте экземпляр
              ``LearnablePositionalEmbedding(max_len, d_model)``.
            - LayerNorm: ``nn.LayerNorm(d_model)`` при ``layer_norm=True``,
              иначе ``nn.Identity()``.
            - Dropout: ``nn.Dropout(p=dropout)``.

        Args:
            vocab_size: Размер словаря.
            d_model: Размерность эмбеддинга.
            max_len: Максимальная длина последовательности.
            pos_encoding: ``"sinusoidal"`` или ``"learnable"``.
            dropout: Вероятность dropout.
            layer_norm: Применять ли LayerNorm после сложения эмбеддингов.
            pad_idx: Индекс паддинг-токена.

        Raises:
            ValueError: Если ``pos_encoding`` не входит в
                ``_VALID_PE_TYPES``.
        """
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(
                f"pos_encoding '{pos_encoding}' not in allowed list of {self._VALID_PE_TYPES}"
            )

        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.pad_idx = pad_idx
        self.pos_encoding = pos_encoding

        self.dropout = nn.Dropout(p=dropout)
        self.token_embedding = nn.Embedding(
            self.vocab_size, self.d_model, padding_idx=pad_idx
        )

        if self.pos_encoding == "sinusoidal":
            self.register_buffer(
                tensor=sinusoidal_positional_encoding(self.max_len, self.d_model),
                name="pe",
                persistent=False,
            )
        else:
            self.pe = LearnablePositionalEmbedding(self.max_len, self.d_model)

        self.ln = nn.LayerNorm(d_model) if layer_norm else nn.Identity()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Пропускает входные идентификаторы через эмбеддинг-пайплайн.

        Порядок операций:
            1. Token-эмбеддинг → умножить на ``sqrt(d_model)``.
            2. Прибавить позиционное кодирование (срез до ``seq_len``
               для синусоидального; вызов ``LearnablePositionalEmbedding``
               для обучаемого).
            3. LayerNorm (если включён).
            4. Dropout.

        Args:
            input_ids: Тензор ``(batch_size, seq_len)``, ``torch.long``.

        Returns:
            Тензор ``(batch_size, seq_len, d_model)``.

        Raises:
            ValueError: Если ``seq_len > max_len``.
        """
        _, seq_len = input_ids.shape
        if seq_len > self.max_len:
            raise ValueError(
                "input shape must have seq_len less than max_len for pos emb!"
            )

        emb = self.token_embedding(input_ids)
        emb *= math.sqrt(self.d_model)

        if self.pos_encoding == "sinusoidal":
            emb += self.pe[:seq_len, :]
        else:
            emb = self.pe(emb)

        emb = self.ln(emb)
        return self.dropout(emb)