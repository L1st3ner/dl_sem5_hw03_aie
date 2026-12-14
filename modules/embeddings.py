from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    if max_len < 1 or d_model < 1:
        raise ValueError("Expected positive dimensions")
    pos = torch.arange(max_len, dtype=torch.float64)[:, None]
    freq = 10000.0 ** (-torch.arange(0, d_model, 2, dtype=torch.float64) / d_model)
    angles = pos * freq
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :d_model].float()


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("Expected positive dimensions")
        self.positions = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.positions.num_embeddings:
            raise ValueError("Sequence exceeds max_len")
        return x + self.positions.weight[:x.size(1)]


def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("Empty batch")
    lengths = torch.tensor([len(seq) for seq in sequences])
    ids = nn.utils.rnn.pad_sequence(
        [torch.as_tensor(seq, dtype=torch.long) for seq in sequences],
        batch_first=True, padding_value=pad_id,
    )
    return ids, torch.arange(ids.size(1)) < lengths[:, None]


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
        self.max_len = max_len
        self.scale = math.sqrt(d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False)
        elif pos_encoding == "learnable":
            self.pe = LearnablePositionalEmbedding(max_len, d_model)
        else:
            raise ValueError(f"Unknown positional encoding: {pos_encoding}")
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.size(1)
        if length > self.max_len:
            raise ValueError("Sequence exceeds max_len")
        x = self.token_embedding(input_ids) * self.scale
        x = self.pe(x) if isinstance(self.pe, nn.Module) else x + self.pe[:length]
        return self.dropout(self.norm(x))
