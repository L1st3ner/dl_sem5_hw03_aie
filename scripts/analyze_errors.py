from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from bonus.b2_distillation._teacher_loader import load_teacher
from scripts.train_vit import (
    EUROSAT_CLASSES,
    NUM_CLASSES,
    collect_predictions,
    get_dataloaders,
    set_seed,
)


def main() -> None:
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_teacher("results/model.pt", NUM_CLASSES, device)
    _, _, test_loader = get_dataloaders(batch_size=64, num_workers=0)
    predictions, labels = collect_predictions(model, test_loader, device)
    recorded = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))

    if not np.isclose((predictions == labels).mean(), recorded["test_acc"], atol=1e-12):
        raise ValueError("Loaded checkpoint does not reproduce the recorded test accuracy")

    matrix = confusion_matrix(labels, predictions, labels=list(range(NUM_CLASSES)))
    pairs = [
        {
            "class_a": EUROSAT_CLASSES[first],
            "class_b": EUROSAT_CLASSES[second],
            "a_to_b": int(matrix[first, second]),
            "b_to_a": int(matrix[second, first]),
            "total": int(matrix[first, second] + matrix[second, first]),
        }
        for first in range(NUM_CLASSES)
        for second in range(first + 1, NUM_CLASSES)
    ]
    pairs.sort(key=lambda pair: pair["total"], reverse=True)
    result = {
        "teacher_sha256": hashlib.sha256(Path("results/model.pt").read_bytes()).hexdigest(),
        "class_names": EUROSAT_CLASSES,
        "confusion_matrix": matrix.tolist(),
        "error_pairs": pairs,
        "test_examples": len(labels),
        "test_errors": int((predictions != labels).sum()),
    }
    Path("results/error_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    selected = []
    for pair in pairs:
        first = EUROSAT_CLASSES.index(pair["class_a"])
        second = EUROSAT_CLASSES.index(pair["class_b"])

        for true_id, predicted_id in [(first, second), (second, first)]:
            indices = np.flatnonzero((labels == true_id) & (predictions == predicted_id))
            if len(indices):
                selected.append(int(indices[0]))
            if len(selected) == 6:
                break

        if len(selected) == 6:
            break

    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax in axes.flat:
        ax.axis("off")

    for ax, index in zip(axes.flat, selected, strict=False):
        example = test_loader.dataset.ds[index]
        ax.imshow(example["image"])
        ax.set_title(
            f"True: {EUROSAT_CLASSES[labels[index]]}\nPred: {EUROSAT_CLASSES[predictions[index]]}",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig("results/error_examples.png", dpi=140)
    plt.close(fig)
    print(json.dumps(pairs[:5], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
