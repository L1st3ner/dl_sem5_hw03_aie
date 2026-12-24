from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DistillationLoss(nn.Module):
    def __init__(self, alpha: float = 0.5, temperature: float = 4.0) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if temperature < 1.0:
            raise ValueError(f"temperature must be >= 1.0, got {temperature}")
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def forward(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
            raise ValueError("student_logits and teacher_logits must have the same (B, C) shape")
        if labels.ndim != 1 or labels.size(0) != student_logits.size(0):
            raise ValueError("labels must have shape (B,) matching the logits batch")

        temperature = self.temperature
        kl_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            F.softmax(teacher_logits / temperature, dim=-1),
            reduction="batchmean",
        )
        ce_loss = F.cross_entropy(student_logits, labels)

        return self.alpha * temperature**2 * kl_loss + (1 - self.alpha) * ce_loss
