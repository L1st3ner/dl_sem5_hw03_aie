from __future__ import annotations

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from bonus.b2_distillation._train_utils import evaluate, set_seed
from bonus.b2_distillation.distillation_loss import DistillationLoss


def train_student_with_distillation(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    lr: float = 0.001,
    alpha: float = 0.5,
    temperature: float = 4.0,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, list[float]]:
    if epochs < 1:
        raise ValueError("epochs must be positive")

    set_seed(seed)
    student = student.to(device)
    teacher = teacher.to(device).eval()
    teacher.requires_grad_(False)
    criterion_train = DistillationLoss(alpha=alpha, temperature=temperature)
    criterion_eval = nn.CrossEntropyLoss()
    optimizer = AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        student.train()
        running_loss = 0.0
        seen = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)
            loss = criterion_train(student_logits, teacher_logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        if seen == 0:
            raise ValueError("train_loader has no batches. Check batch_size and drop_last")

        scheduler.step()
        val_loss, val_acc = evaluate(student, val_loader, criterion_eval, device)
        history["train_loss"].append(running_loss / seen)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch + 1}/{epochs}: train_loss={running_loss / seen:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

    return history


def train_student_baseline(
    student: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    lr: float = 0.001,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, list[float]]:
    if epochs < 1:
        raise ValueError("epochs must be positive")

    set_seed(seed)
    student = student.to(device)

    criterion_train = nn.CrossEntropyLoss()
    criterion_eval = nn.CrossEntropyLoss()
    optimizer = AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        student.train()
        running_loss = 0.0
        seen = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            student_logits = student(images)
            loss = criterion_train(student_logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        if seen == 0:
            raise ValueError("train_loader has no batches. Check batch_size and drop_last")

        scheduler.step()
        val_loss, val_acc = evaluate(student, val_loader, criterion_eval, device)
        history["train_loss"].append(running_loss / seen)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch + 1}/{epochs}: train_loss={running_loss / seen:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

    return history
