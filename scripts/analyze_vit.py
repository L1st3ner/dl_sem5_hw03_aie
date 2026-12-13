"""
Разбор ошибок обученной ViT-Tiny на test EuroSAT.

Usage:
    python -m scripts.analyze_vit --device mps

Читает results/model.pt и печатает точность по классам и самые частые
пары (истинный класс -> предсказанный) из confusion matrix.
"""

from __future__ import annotations

import argparse

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from scripts.train_vit import (
    EUROSAT_CLASSES,
    NUM_CLASSES,
    RESULTS_DIR,
    collect_predictions,
    get_dataloaders,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()

    # веса берем из model.pt, поэтому предобученные из сети не нужны
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(RESULTS_DIR / "model.pt", map_location="cpu"))
    model.to(args.device)

    _, _, test_loader = get_dataloaders(batch_size=128, num_workers=args.num_workers)
    preds, labels = collect_predictions(model, test_loader, args.device)
    cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))

    print(f"test accuracy: {(preds == labels).mean():.4f} on {len(labels)} images")
    print("\nper-class accuracy:")
    for i, name in enumerate(EUROSAT_CLASSES):
        print(f"  {name:22s} {cm[i, i] / cm[i].sum():.3f}  ({cm[i].sum()} images)")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    print(f"\ntop confusions (true -> predicted), {off.sum()} errors in total:")
    order = np.argsort(off, axis=None)[::-1][: args.top]
    for flat in order:
        i, j = np.unravel_index(flat, off.shape)
        if off[i, j] == 0:
            break
        print(f"  {EUROSAT_CLASSES[i]:22s} -> {EUROSAT_CLASSES[j]:22s} {off[i, j]}")

    print("\nsymmetric pairs (both directions):")
    sym = off + off.T
    iu = np.triu_indices(NUM_CLASSES, k=1)
    for k in np.argsort(sym[iu])[::-1][:5]:
        i, j = iu[0][k], iu[1][k]
        print(f"  {EUROSAT_CLASSES[i]} <-> {EUROSAT_CLASSES[j]}: {sym[i, j]}")


if __name__ == "__main__":
    main()
