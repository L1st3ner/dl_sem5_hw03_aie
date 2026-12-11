"""Бонус B1.2: извлечение mean/CLS эмбеддингов TransformerEncoder."""

from __future__ import annotations

import torch

from modules.transformer import TransformerEncoder

_VALID_POOLING: frozenset[str] = frozenset({"mean", "cls"})
# ======================================================================
# Задание B1.2. Извлечение эмбеддингов
# ======================================================================

def extract_embeddings(
    model: TransformerEncoder,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str = "mean",
) -> torch.Tensor:
    """Возвращает эмбеддинги ``(B, D)`` без градиентов.

    Прямой проход выполняется в eval-режиме внутри ``torch.no_grad``.
    Mean pooling учитывает маску и защищён от деления на ноль;
    CLS pooling выбирает первую позицию. Исходный train/eval-режим
    восстанавливается в finally, включая случай исключения в forward.
    Недопустимый pooling вызывает ``ValueError``.
    """
    if pooling not in _VALID_POOLING:
        raise ValueError(f"Unknown pooling {pooling!r}; expected 'mean' or 'cls'")
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            hidden = model(input_ids, attention_mask)
            if pooling == "cls":
                embeddings = hidden[:, 0, :]
            else:
                mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
                embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            return embeddings.detach()
    finally:
        model.train(was_training)
