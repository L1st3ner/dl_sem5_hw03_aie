from __future__ import annotations

import torch

from modules.transformer import TransformerEncoder

_VALID_POOLING: frozenset[str] = frozenset({"mean", "cls"})


def extract_embeddings(
    model: TransformerEncoder,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str = "mean",
) -> torch.Tensor:
    if pooling not in _VALID_POOLING:
        raise ValueError(f"pooling must be one of {sorted(_VALID_POOLING)}, got {pooling!r}")

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            hidden = model(input_ids, attention_mask=attention_mask)
            if pooling == "cls":
                return hidden[:, 0, :].detach()

            mask = attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            return pooled.detach()
    finally:
        if was_training:
            model.train()
