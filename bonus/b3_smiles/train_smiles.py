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
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if lr <= 0:
        raise ValueError(f"lr must be > 0, got {lr}")

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        model.train()
        running_sq = 0.0
        running_n = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["target"].to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(input_ids, attention_mask)
            loss = criterion(preds.squeeze(-1), target)
            loss.backward()
            optimizer.step()

            running_sq += loss.item() * target.numel()
            running_n += target.numel()

        history["train_loss"].append(running_sq / running_n)
        history["val_loss"].append(evaluate_mse(model, val_loader, device=device))

    return history


# Вопрос B3: посмотрите на loss_curves.png и количество параметров у модели. В каких
# случаях имеет смысл использовать Transformer, а когда достаточно baseline'а?
#
# Ответ: на ESOL трансформер выигрывает у baseline с запасом. На test R² 0.84 против
# 0.70, RMSE 0.83 против 1.13 logS, MAE 0.57 против 0.88. Платим за это параметрами:
# 269 697 против 1 057, в 255 раз больше.
#
# Baseline упирается в потолок. После 25-й эпохи val MSE у него стоит на 0.48, train
# тоже почти не падает, так что дело в слабой модели, и больше данных ей вряд ли
# помогут. Мешок токенов видит только состав молекулы: сколько в ней C, O, N,
# галогенов. Как атомы соединены и где кольца, он не знает. Трансформер это видит
# через внимание и позиции, и уже после первой эпохи его val ниже лучшего val
# у baseline. У него другая беда: train MSE к концу 0.08, а val держится около
# 0.13–0.15 и скачет от эпохи к эпохе. На 900 молекулах модель начинает запоминать
# выборку.
#
# Я бы брал трансформер, когда свойство зависит от структуры, а не только от
# состава, и примеров хотя бы сотни, лучше тысячи (или есть предобученная модель).
# Baseline хватит, если данных совсем мало, свойство почти складывается из вкладов
# атомов (молярная масса, грубая оценка logP) или модель должна быть крошечной
# и понятной. Обучать его стоит всегда, чтобы было с чем сравнить: если трансформер
# его не обходит, лишние параметры ничего не дают.