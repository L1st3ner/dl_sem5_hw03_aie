"""Multi-task ViT: общий backbone → классификационная + регрессионная головы.

    image → backbone → features (B, D)
                          ├→ cls_head: Linear(D, num_classes) → (B, C)
                          └→ reg_head: Linear(D, 1)           → (B, 1)
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ===========================================================================
# B4.2. Multi-task модель
# ===========================================================================
class MultiTaskViT(nn.Module):
    """Multi-task обёртка над общим vision backbone.

    Args:
        backbone: Feature extractor, ``forward(x) → (B, d_model)``.
        d_model: Размерность выхода backbone.
        num_classes: Число классов для классификационной головы (default 10).

    Raises:
        ValueError: Если ``d_model < 1`` или ``num_classes < 1``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        d_model: int,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        self.backbone = backbone
        self.cls_head = nn.Linear(d_model, num_classes)
        self.reg_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Возвращает ``{"cls_logits": (B, C), "reg_pred": (B, 1)}``."""
        features = self.backbone(x)  # (B, d_model)
        return {
            "cls_logits": self.cls_head(features),
            "reg_pred": self.reg_head(features),
        }