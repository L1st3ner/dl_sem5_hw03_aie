from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def collate_fn(
    sequences: list[list[int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        return torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.bool)

    tokens = [torch.as_tensor(sequence, dtype=torch.long) for sequence in sequences]
    input_ids = pad_sequence(tokens, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([sequence.numel() for sequence in tokens])
    attention_mask = torch.arange(input_ids.size(1)) < lengths.unsqueeze(1)
    return input_ids, attention_mask


class TokenEmbeddingPipeline(nn.Module):
    def __init__(
        self, vocab_size: int, d_model: int, max_len: int, dropout: float, pad_idx: int
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)

        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
        angles = positions * frequencies
        encoding = torch.empty(max_len, d_model)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, : d_model // 2].cos()
        self.register_buffer("position_encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.size(1)
        if length > self.position_encoding.size(1):
            raise ValueError(f"Sequence length {length} exceeds the positional encoding size")
        embedded = self.embedding(input_ids)
        return self.dropout(embedded + self.position_encoding[:, :length].to(embedded.dtype))
