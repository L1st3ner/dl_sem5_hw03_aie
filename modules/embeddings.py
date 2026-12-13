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
    if max_len < 1 or d_model < 1:
        raise ValueError(f"max_len and d_model must be >= 1, got max_len={max_len}, d_model={d_model}")

    # углы считаем в float64: относительная ошибка частоты в float32 (~1e-7)
    # умножается на позицию p, и при p в тысячи sin/cos уезжают уже в 4-м знаке
    position = torch.arange(max_len, dtype=torch.float64).unsqueeze(1)    # (N, 1)
    two_k = torch.arange(0, d_model, 2, dtype=torch.float64)                # (ceil(d/2),)
    angles = position * torch.exp(-math.log(10000.0) * two_k / d_model)     # (N, ceil(d/2))

    pe = torch.zeros(max_len, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles[:, : d_model // 2])  # при нечетном d_model косинусов на один меньше
    return pe.float()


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
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError(f"max_len and d_model must be >= 1, got max_len={max_len}, d_model={d_model}")
        self.max_len = max_len
        self.d_model = d_model
        # маленький разброс, как у позиционных эмбеддингов BERT и ViT:
        # на старте позиции не забивают сигнал токенов
        self.weight = nn.Parameter(torch.empty(max_len, d_model))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прибавляет позиционные эмбеддинги к входному тензору.

        Args:
            x: Тензор формы ``(batch_size, seq_len, d_model)``.

        Returns:
            Тензор той же формы — ``x + positional_embeddings``.

        Raises:
            ValueError: Если ``seq_len > max_len``.
        """
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_len={self.max_len}")
        return x + self.weight[:seq_len]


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
    if len(sequences) == 0:
        raise ValueError("collate_fn got an empty batch")

    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    max_len = int(lengths.max())
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(sequences):
        input_ids[i, : len(seq)] = torch.as_tensor(seq, dtype=torch.long)

    # маску строим по длинам, а не как input_ids != pad_id:
    # настоящий токен вполне может совпасть с pad_id
    attention_mask = torch.arange(max_len) < lengths.unsqueeze(1)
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
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"pos_encoding must be one of {self._VALID_PE_TYPES}, got {pos_encoding!r}")

        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.scale = math.sqrt(d_model)

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            # буфер, а не параметр: не обучается, но переезжает на device вместе с модулем
            self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False)
        else:
            self.positional_embedding = LearnablePositionalEmbedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(p=dropout)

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
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_len={self.max_len}")

        # множитель sqrt(d_model) из Attention Is All You Need. Там эмбеддинги
        # стартовали с std ~ 1/sqrt(d_model), и множитель выравнивал их с PE.
        # У nn.Embedding std = 1, так что здесь токен по норме примерно
        # в sqrt(2 * d_model) раз больше позиционного вектора, а LayerNorm
        # дальше нормирует уже их сумму
        x = self.token_embedding(input_ids) * self.scale
        if self.pos_encoding == "sinusoidal":
            x = x + self.pe[:seq_len]
        else:
            x = self.positional_embedding(x)
        return self.dropout(self.layer_norm(x))
