from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")

    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
    angles = positions * frequencies
    encoding = torch.empty(max_len, d_model, dtype=torch.float32)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, : d_model // 2].cos()
    return encoding


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")

        self.max_len = max_len
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        if length > self.max_len:
            raise ValueError(f"Sequence length {length} exceeds max_len={self.max_len}")

        return x + self.embedding.weight[:length].to(x.dtype)


def collate_fn(
    sequences: list[list[int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must not be empty")

    tokens = [torch.as_tensor(sequence, dtype=torch.long) for sequence in sequences]
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([sequence.numel() for sequence in tokens])
    attention_mask = torch.arange(input_ids.size(1)) < lengths.unsqueeze(1)
    return input_ids, attention_mask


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
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"Unsupported positional encoding: {pos_encoding!r}")

        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.scale = math.sqrt(d_model)
        if pos_encoding == "sinusoidal":
            self.register_buffer(
                "pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False
            )
        else:
            self.pe = LearnablePositionalEmbedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.size(1)
        if length > self.max_len:
            raise ValueError(f"Sequence length {length} exceeds max_len={self.max_len}")

        embedded = self.embedding(input_ids) * self.scale
        if self.pos_encoding == "sinusoidal":
            embedded = embedded + self.pe[:length].to(embedded.dtype)
        else:
            embedded = self.pe(embedded)
        return self.dropout(self.norm(embedded))
