import torch
from torch import nn

from modules.transformer import TransformerEncoder


def masked_mean_pooling(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    if (
        hidden_states.ndim != 3
        or attention_mask.shape != hidden_states.shape[:2]
    ):
        raise ValueError(
            f"Incompatible shapes: hidden={tuple(hidden_states.shape)}, "
            f"attention_mask={tuple(attention_mask.shape)}"
        )

    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    token_sum = (hidden_states * mask).sum(dim=1)
    token_count = mask.sum(dim=1).clamp(min=1)
    return token_sum / token_count


class TextClassifier(nn.Module):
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
        super().__init__()
        if pooling not in self._VALID_POOLING:
            raise ValueError(f"Unknown pooling: {pooling}")

        self.encoder = TransformerEncoder(
            vocab_size,
            d_model,
            num_heads,
            d_ff,
            num_layers,
            max_len,
            dropout,
            pad_idx,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)
        self.pooling = pooling
        self.pad_idx = pad_idx

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx

        hidden = self.encoder(input_ids, attention_mask)
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            pooled = masked_mean_pooling(hidden, attention_mask)
        return self.head(self.dropout(pooled))
