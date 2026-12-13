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

    Recipe:
        - Оптимизатор: ``Adam(model.parameters(), lr=lr)``.
        - Loss: ``MultiTaskLoss(alpha=alpha)``.
        - Каждую эпоху: train-loop → ``evaluate_multitask`` на val.

    Args:
        model: Модель с ``forward(x) → {"cls_logits": ..., "reg_pred": ...}``.
        train_loader: DataLoader с train-сплитом; батч — словарь с ключами
            ``"image"``, ``"cls_target"``, ``"reg_target"``.
        val_loader: DataLoader с val-сплитом (для мониторинга).
        epochs: Число эпох (>= 1).
        lr: Learning rate (> 0).
        alpha: Вес CE в multi-task loss, передаётся в ``MultiTaskLoss``.
        device: ``"cpu"`` или ``"cuda"``.

    Returns:
        Словарь:
            - ``"train_loss"``: ``list[float]`` длины ``epochs``,
            - ``"val_cls_acc"``: ``list[float]`` длины ``epochs``,
            - ``"val_reg_mse"``: ``list[float]`` длины ``epochs``.

    Raises:
        ValueError: Если ``epochs < 1`` или ``lr <= 0``.

    Hint:
        1. ``model.to(device)``.
        2. Создать ``MultiTaskLoss(alpha=alpha)`` и ``Adam``.
        3. Цикл по эпохам:
           a. ``model.train()``.
           b. Для каждого батча: forward → loss → backward → step.
              Не забудьте ``optimizer.zero_grad(set_to_none=True)`` перед backward.
              ``running_loss += loss.item() * images.size(0)``.
           c. ``epoch_loss = running_loss / total_samples``.
           d. ``val_metrics = evaluate_multitask(model, val_loader, device)``.
           e. Записать в историю.
        4. Вернуть историю.
    """
    if epochs < 1 or lr <= 0:
        raise ValueError("epochs and lr must be positive")
    model.to(device)
    criterion = MultiTaskLoss(alpha)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_cls_acc": [], "val_reg_mse": []}
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            cls_target = batch["cls_target"].to(device)
            reg_target = batch["reg_target"].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(images)
            loss = criterion(out["cls_logits"], out["reg_pred"], cls_target, reg_target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
        metrics = evaluate_multitask(model, val_loader, device=device)
        history["train_loss"].append(running_loss / total_samples)
        history["val_cls_acc"].append(metrics["cls_accuracy"])
        history["val_reg_mse"].append(metrics["reg_mse"])
        print(f"Epoch {epoch + 1}/{epochs}: train_loss={history['train_loss'][-1]:.4f}, val_cls_acc={metrics['cls_accuracy']:.4f}, val_reg_mse={metrics['reg_mse']:.6f}", flush=True)
    return history
