"""Цикл обучения multi-task модели.

Функции:
    train_multitask: обучает модель с ``MultiTaskLoss`` и возвращает
        историю ``{train_loss, val_cls_acc, val_reg_mse}`` по эпохам.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bonus.b4_multitask._train_utils import evaluate_multitask
from bonus.b4_multitask.multitask_loss import MultiTaskLoss


# ===========================================================================
# B4.4. Обучение multi-task модели
# ===========================================================================
def train_multitask(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = 1e-3,
    alpha: float = 0.5,
    device: str = "cpu",
) -> dict[str, list[float]]:
    """Обучает multi-task модель и возвращает историю по эпохам.

    Recipe: ``Adam(model.parameters(), lr=lr)`` + ``MultiTaskLoss(alpha)``;
    каждую эпоху — train-loop и ``evaluate_multitask`` на val.

    Returns:
        ``{"train_loss": [...], "val_cls_acc": [...], "val_reg_mse": [...]}``,
        каждый список длины ``epochs``.

    Raises:
        ValueError: Если ``epochs < 1`` или ``lr <= 0``.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if lr <= 0:
        raise ValueError(f"lr must be > 0, got {lr}")

    model.to(device)
    criterion = MultiTaskLoss(alpha=alpha)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_cls_acc": [],
        "val_reg_mse": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            cls_t = batch["cls_target"].to(device)
            reg_t = batch["reg_target"].to(device)

            out = model(images)
            loss = criterion(out["cls_logits"], out["reg_pred"], cls_t, reg_t)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

        epoch_loss = running_loss / max(total_samples, 1)
        val_metrics = evaluate_multitask(model, val_loader, device=device)

        history["train_loss"].append(float(epoch_loss))
        history["val_cls_acc"].append(float(val_metrics["cls_accuracy"]))
        history["val_reg_mse"].append(float(val_metrics["reg_mse"]))
        print(
            f"Epoch {epoch:2d}/{epochs} | loss {epoch_loss:.4f} | "
            f"val_acc {val_metrics['cls_accuracy']:.4f} | "
            f"val_mse {val_metrics['reg_mse']:.6f}"
        )

    return history