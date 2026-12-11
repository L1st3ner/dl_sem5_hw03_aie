"""Раздел 4.1N: masked mean pooling и классификатор на собственном энкодере."""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.transformer import TransformerEncoder


# ======================================================================
# Задание 4.1N. Masked mean pooling и TextClassifier
# ======================================================================

def masked_mean_pooling(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Усредняет ``hidden_states (B, L, D)`` по разрешённым позициям маски.

    ``attention_mask`` имеет форму ``(B, L)``; ``True`` означает токен.
    Маска приводится к dtype скрытых состояний и расширяется до ``(B, L, 1)``.
    Пустая строка даёт нулевой вектор благодаря clamp делителя снизу единицей.
    Несогласованные формы вызывают ``ValueError``. Операции сохраняют градиенты.
    """
    if (
        hidden_states.ndim != 3
        or attention_mask.ndim != 2
        or hidden_states.shape[:2] != attention_mask.shape
    ):
        raise ValueError(
            "Expected hidden_states (B, L, D) and attention_mask (B, L), "
            f"got {tuple(hidden_states.shape)} and {tuple(attention_mask.shape)}"
        )
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class TextClassifier(nn.Module):
    """TransformerEncoder → mean/CLS pooling → dropout → линейная голова.

    Эмбеддинги входят в энкодер. ``mean`` учитывает только настоящие токены,
    ``cls`` выбирает первую позицию. Выход — логиты без softmax.
    """

    _VALID_POOLING = ("mean", "cls")

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
        pooling: str = "mean",
    ) -> None:
        """Создаёт энкодер и голову ``d_model → num_classes``.

        Допустимые значения ``pooling``: ``mean`` и ``cls``;
        остальные вызывают ``ValueError``.
        """
        super().__init__()
        if pooling not in self._VALID_POOLING:
            raise ValueError(f"Unknown pooling {pooling!r}; expected 'mean' or 'cls'")
        self.pooling = pooling
        self.pad_idx = pad_idx
        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout, pad_idx
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Возвращает логиты ``(B, num_classes)`` для id ``(B, L)``.

        При отсутствии маски она строится как ``input_ids != pad_idx``.
        В энкодер передаётся двумерная маска; после pooling применяются
        dropout и линейная голова.
        """
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx
        hidden = self.encoder(input_ids, attention_mask)
        pooled = (
            hidden[:, 0]
            if self.pooling == "cls"
            else masked_mean_pooling(hidden, attention_mask)
        )
        return self.head(self.dropout(pooled))
