from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:


    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be at least 1")

    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    even_dims = torch.arange(0, d_model, 2, dtype=torch.float32)
    angles = positions / (10000 ** (even_dims / d_model))

    encoding = torch.empty(max_len, d_model, dtype=torch.float32)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, :d_model // 2].cos()
    return encoding


class LearnablePositionalEmbedding(nn.Module):


    def __init__(self, max_len: int, d_model: int) -> None:


        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be at least 1")
        self.max_len = max_len
        self.embedding = nn.Parameter(torch.empty(max_len, d_model))
        nn.init.normal_(self.embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:


        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")
        return x + self.embedding[:seq_len]


def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:


    if not sequences:
        raise ValueError("Cannot collate an empty batch")

    shape = (len(sequences), max(map(len, sequences)))
    input_ids = torch.full(shape, pad_id, dtype=torch.long)
    attention_mask = torch.zeros(shape, dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        length = len(sequence)
        input_ids[row, :length] = torch.as_tensor(sequence, dtype=torch.long)
        attention_mask[row, :length] = True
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
        self.scale = math.sqrt(d_model)
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            encoding = sinusoidal_positional_encoding(max_len, d_model)
            self.register_buffer("positional_encoding", encoding, persistent=False)
        else:
            self.positional_embedding = LearnablePositionalEmbedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:


        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}")

        x = self.token_embedding(input_ids) * self.scale
        if self.pos_encoding == "sinusoidal":
            x = x + self.positional_encoding[:seq_len]
        else:
            x = self.positional_embedding(x)
        return self.dropout(self.layer_norm(x))
