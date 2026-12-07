"""Извлечение эмбеддингов из TransformerEncoder с пулингом.

Функции:
    extract_embeddings — извлечение эмбеддингов с mean/cls пулингом
                         (задание B1.2).
"""

from __future__ import annotations

import torch

from modules.transformer import TransformerEncoder

_VALID_POOLING: frozenset[str] = frozenset({"mean", "cls"})


# ======================================================================
# Задание B1.2. Извлечение эмбеддингов
# ======================================================================

def extract_embeddings(model, input_ids, attention_mask, pooling="mean"):
    if pooling not in _VALID_POOLING:
        raise ValueError(f"pooling must be one of {sorted(_VALID_POOLING)}, got {pooling!r}")

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            hidden = model(input_ids, attention_mask)  # (B, L, d_model)

            if pooling == "cls":
                emb = hidden[:, 0, :]
            else:  # mean
                mask = attention_mask.to(hidden.dtype).unsqueeze(-1)  # (B, L, 1)
                summed = (hidden * mask).sum(dim=1)                    # (B, d_model)
                counts = mask.sum(dim=1).clamp_min(1.0)                # (B, 1)
                emb = summed / counts
    finally:
        if was_training:
            model.train()

    return emb.detach()