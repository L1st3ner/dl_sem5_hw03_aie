from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")

    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    angles = positions * frequencies
    encoding = torch.zeros(max_len, d_model, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles[:, : d_model // 2])

    return encoding


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()

        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")

        self.max_len = max_len
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")

        positions = torch.arange(seq_len, device=x.device)

        return x + self.embedding(positions).unsqueeze(0)


def collate_fn(sequences: list[list[int]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must not be empty")

    lengths = torch.tensor([len(sequence) for sequence in sequences])
    max_len = int(lengths.max())
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)

    for index, sequence in enumerate(sequences):
        input_ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)

    attention_mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)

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
            raise ValueError(f"Unknown pos_encoding: {pos_encoding}")
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")

        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

        if pos_encoding == "sinusoidal":
            self.register_buffer(
                "positional_encoding",
                sinusoidal_positional_encoding(max_len, d_model),
                persistent=False,
            )
        else:
            self.positional_embedding = LearnablePositionalEmbedding(max_len, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")

        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)

        if self.pos_encoding == "sinusoidal":
            x = x + self.positional_encoding[:seq_len].to(dtype=x.dtype)
        else:
            x = self.positional_embedding(x)

        return self.dropout(self.norm(x))
