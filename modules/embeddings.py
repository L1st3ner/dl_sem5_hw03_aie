from __future__ import annotations

import math

import torch
import torch.nn as nn



def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    dimensions = torch.arange(0, d_model, 2, dtype=torch.float32)
    angles = positions * torch.exp(-math.log(10000.0) * dimensions / d_model)
    encoding = torch.empty(max_len, d_model, dtype=torch.float32)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, :d_model // 2].cos()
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
            raise ValueError("Sequence length exceeds max_len")
        return x + self.embedding.weight[:length].to(x.dtype)



def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must not be empty")
    max_len = max(map(len, sequences))
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        input_ids[index, :len(sequence)] = torch.as_tensor(sequence, dtype=torch.long)
        attention_mask[index, :len(sequence)] = True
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
            raise ValueError(f"Unknown positional encoding: {pos_encoding}")
        self.max_len = max_len
        self.d_model = d_model
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            self.register_buffer(
                "positional_encoding",
                sinusoidal_positional_encoding(max_len, d_model),
                persistent=False,
            )
        else:
            self.positional_encoding = LearnablePositionalEmbedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.size(1)
        if length > self.max_len:
            raise ValueError("Sequence length exceeds max_len")
        hidden = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        if self.pos_encoding == "sinusoidal":
            hidden = hidden + self.positional_encoding[:length].to(hidden.dtype)
        else:
            hidden = self.positional_encoding(hidden)
        return self.dropout(self.layer_norm(hidden))
