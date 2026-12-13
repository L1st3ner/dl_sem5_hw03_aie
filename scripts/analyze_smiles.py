"""Точки отсчета для бонуса B3 на тех же сплитах, что и в scripts.train_smiles.

    - формула ESOL Делейни: ее предсказания уже лежат в CSV отдельной колонкой
    - линейная регрессия (RidgeCV) на частотах токенов, то есть на том же
      признаке, что видит BagOfTokensBaseline, и на абсолютных количествах

Usage:
    python -m scripts.analyze_smiles --seeds 42 1 2 3
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score

from modules.tokenization import SmilesTokenizer

CSV_PATH = "bonus/b3_smiles/data/esol.csv"


def split_indices(n: int, seed: int) -> tuple[list[int], list[int]]:
    """train и test индексы ровно как в load_esol (80 / 10 / 10)."""
    n_test = n_val = round(n * 0.1)
    n_train = n - n_val - n_test
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return perm[:n_train], perm[n_train + n_val:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    smiles = [r["smiles"].strip() for r in rows]
    y = np.array([float(r["measured log solubility in mols per litre"]) for r in rows])
    delaney = np.array([float(r["ESOL predicted log solubility in mols per litre"]) for r in rows])

    tokenizer = SmilesTokenizer()
    tokenizer.fit(smiles)
    counts = np.zeros((len(smiles), tokenizer.vocab_size))
    for i, s in enumerate(smiles):
        for token_id in tokenizer.encode(s, add_special=True):
            counts[i, token_id] += 1
    freqs = counts / counts.sum(axis=1, keepdims=True)

    for seed in args.seeds:
        train, test = split_indices(len(smiles), seed)
        line = [f"seed {seed:2d}: Delaney R2 {r2_score(y[test], delaney[test]):.3f} "
                f"RMSE {mean_squared_error(y[test], delaney[test]) ** 0.5:.3f}"]
        for name, X in (("ridge freq", freqs), ("ridge counts", counts)):
            model = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(X[train], y[train])
            line.append(f"{name} R2 {r2_score(y[test], model.predict(X[test])):.3f}")
        print(" | ".join(line))


if __name__ == "__main__":
    main()
