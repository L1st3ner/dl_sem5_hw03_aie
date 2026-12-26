"""Render B4 training metrics with separate readable scales.

Usage:
    python -m scripts.plot_multitask_metrics

The plot is derived only from the real metrics written by train_multitask.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_metrics(metrics_path: Path, output_path: Path) -> None:
    """Plot train loss and validation metrics on comparable independent axes."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    history = metrics["train_history"]
    train_loss = np.asarray(history["train_loss"], dtype=float)
    val_cls_acc = np.asarray(history["val_cls_acc"], dtype=float)
    val_reg_mse = np.asarray(history["val_reg_mse"], dtype=float)

    lengths = {len(train_loss), len(val_cls_acc), len(val_reg_mse)}
    if len(lengths) != 1 or not train_loss.size:
        raise ValueError("Training history must contain equally sized non-empty series.")
    if not all(np.isfinite(values).all() for values in (train_loss, val_cls_acc, val_reg_mse)):
        raise ValueError("Training history contains non-finite values.")
    if np.any((val_cls_acc < 0) | (val_cls_acc > 1)) or np.any(val_reg_mse < 0):
        raise ValueError("Validation metrics are outside their valid ranges.")

    epochs = np.arange(1, train_loss.size + 1)
    fig, (loss_ax, metric_ax) = plt.subplots(1, 2, figsize=(12, 4.5))

    loss_ax.plot(epochs, train_loss, marker="o", color="tab:blue", label="Train loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_title("Multi-task training loss")
    loss_ax.grid(True, alpha=0.3)
    loss_ax.legend()

    cls_line = metric_ax.plot(
        epochs, val_cls_acc, marker="o", color="tab:blue", label="Validation accuracy"
    )
    metric_ax.set_xlabel("Epoch")
    metric_ax.set_ylabel("Classification accuracy")
    metric_ax.set_title("Validation metrics")
    metric_ax.set_ylim(
        max(0.0, float(val_cls_acc.min()) - 0.02),
        min(1.0, float(val_cls_acc.max()) + 0.01),
    )
    metric_ax.grid(True, alpha=0.3)

    mse_ax = metric_ax.twinx()
    mse_line = mse_ax.plot(
        epochs, val_reg_mse, marker="s", color="tab:orange", label="Validation regression MSE"
    )
    mse_ax.set_ylabel("Regression MSE")
    mse_ax.set_ylim(0, max(float(val_reg_mse.max()) * 1.15, 1e-8))
    metric_ax.legend(cls_line + mse_line, [line.get_label() for line in cls_line + mse_line], loc="best")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics", type=Path, default=Path("results/bonus/b4_multitask/metrics.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/bonus/b4_multitask/loss_curves.png")
    )
    args = parser.parse_args()
    plot_metrics(args.metrics, args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
