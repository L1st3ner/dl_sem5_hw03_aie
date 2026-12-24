from __future__ import annotations

import timm
from torch import nn

_BASE_MODEL = "vit_tiny_patch16_224"
_MAX_BLOCKS = 12


def build_student_vit(num_classes: int, num_blocks: int = 3) -> nn.Module:
    if num_classes < 1 or not 1 <= num_blocks <= 12:
        raise ValueError("num_classes must be positive and num_blocks must be in [1, 12]")

    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,
        num_classes=num_classes,
    )
    model.blocks = nn.Sequential(*list(model.blocks)[:num_blocks])

    return model
