"""Цикл обучения для ESOL-регрессоров.

Функции:
    train_regressor — обучение с MSE-loss и Adam, с историей по эпохам
                      (задание B3.3).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from bonus.b3_smiles._train_utils import evaluate_mse


# ======================================================================
# Задание B3.3. Цикл обучения
# ======================================================================

def train_regressor(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict[str, list[float]]:
    """Обучает регрессор с MSE-loss и Adam, собирая историю по эпохам.

    Функция универсальна: она ничего не знает о внутреннем устройстве
    модели и применяется и к ``SmilesTransformerRegressor``, и к
    ``BagOfTokensBaseline``. Благодаря этому обе модели обучаются по
    абсолютно одинаковому рецепту, и разницу в итоговом качестве можно
    приписать именно архитектуре.

    Схема эпохи:
        1. ``model.train()``, итерация по ``train_loader``:
           - перенести ``input_ids``, ``attention_mask``, ``target``
             на ``device``;
           - прогнать модель и привести выход ``(B, 1)`` к ``(B,)``
             через ``.squeeze(-1)`` — иначе MSE между ``(B, 1)`` и
             ``(B,)`` молча broadcast'нется в ``(B, B)`` и посчитает
             полную матрицу попарных разностей;
           - посчитать ``nn.MSELoss()``, сделать шаг оптимизатора;
           - накапливать взвешенную сумму:
             ``running_sq += loss.item() * target.numel()``.
        2. ``train_mse = running_sq / running_n``.
        3. ``val_mse = evaluate_mse(model, val_loader, device=device)``.
        4. Добавить оба значения в ``history``.

    Подсказки:
        - ``optimizer = torch.optim.Adam(model.parameters(), lr=lr)``.
        - ``optimizer.zero_grad(set_to_none=True)`` перед ``backward()``.
        - Не забудьте ``model.to(device)`` до создания оптимизатора.

    Args:
        model: Модель с сигнатурой
            ``forward(input_ids, attention_mask) -> (B, 1)``.
        train_loader: DataLoader обучающей выборки; отдаёт словари
            с ключами ``input_ids``, ``attention_mask``, ``target``.
        val_loader: DataLoader валидационной выборки того же формата.
        epochs: Число эпох обучения.
        lr: Learning rate для Adam.
        device: ``"cpu"`` или ``"cuda"``.

    Returns:
        Словарь ``history``:
            - ``"train_loss"``: list[float] длины ``epochs`` — MSE
              на обучающей выборке;
            - ``"val_loss"``: list[float] длины ``epochs`` — MSE
              на валидационной выборке.

    Raises:
        ValueError: Если ``epochs < 1`` или ``lr <= 0``.
    """
    if epochs < 1 or lr <= 0:
        raise ValueError("epochs and lr must be positive")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["target"].to(device)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(input_ids, attention_mask).squeeze(-1)
            loss = criterion(predictions, target)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * target.numel()
            total_samples += target.numel()

        if total_samples == 0:
            raise ValueError("The training loader produced no samples")
        history["train_loss"].append(total_loss / total_samples)
        history["val_loss"].append(evaluate_mse(model, val_loader, device=device))

    model.train()
    return history
