"""Разбор предсказаний трех запусков 4.3N для отчета (results/nlp/report.md).

Ничего не обучает, только читает results/nlp/<run>/predictions.csv:
    - точность на test-фразах с токенами, которых не было в train, и без них
    - точный тест Макнемара для пар запусков (одни и те же 2 974 фразы)
    - точность по сценариям и самые частые ошибки лучшей модели с примерами

Usage:
    python -m scripts.analyze_text
"""

from __future__ import annotations

import math

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

from scripts.train_text import DATASET_CONFIG, DATASET_NAME, PRETRAINED_NAME, RESULTS_DIR

RUNS = ["scratch", "frozen", "finetune", "frozen_cls"]
PAIRS = [("scratch", "frozen"), ("finetune", "scratch"), ("finetune", "frozen"), ("frozen_cls", "frozen")]


def mcnemar_p(a_only: int, b_only: int) -> float:
    """Двусторонний точный тест Макнемара: биномиальный тест на расхождениях.

    Учитывает только фразы, где одна модель права, а другая нет. Это честнее,
    чем сравнивать две accuracy как независимые, ведь test у моделей общий.
    """
    n, k = a_only + b_only, min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def main() -> None:
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_NAME)
    test = ds["test"].to_pandas().set_index("id")

    runs = [r for r in RUNS if (RESULTS_DIR / r / "predictions.csv").exists()]
    preds = {}
    for run in runs:
        pred = pd.read_csv(RESULTS_DIR / run / "predictions.csv", dtype={"id": str}).set_index("id")
        preds[run] = pred.pred.reindex(test.index)
        test[run] = preds[run] == test.label

    # scratch-модель обновляет только строки эмбеддингов тех токенов, что были
    # в train; для всех остальных у нее остаются случайные векторы
    special = set(tokenizer.all_special_ids)
    seen = {i for ids in tokenizer(list(ds["train"]["text"]))["input_ids"] for i in ids} - special
    test_ids = tokenizer(list(test.text))["input_ids"]
    test["has_unseen"] = [any(i not in seen and i not in special for i in ids) for ids in test_ids]

    print(f"train covers {len(seen):,} of {len(tokenizer):,} token ids ({len(seen) / len(tokenizer):.1%})")
    print(f"test phrases with a token unseen in train: {test.has_unseen.sum()} ({test.has_unseen.mean():.1%})\n")
    by_unseen = test.groupby("has_unseen")
    print(by_unseen[runs].mean().round(3).assign(n=by_unseen.size()), "\n")

    for a, b in PAIRS:
        if a in runs and b in runs:
            a_only, b_only = int((test[a] & ~test[b]).sum()), int((~test[a] & test[b]).sum())
            print(f"{a:>10} vs {b:<8} only {a} right: {a_only:3d}, only {b} right: {b_only:3d}, "
                  f"McNemar p = {mcnemar_p(a_only, b_only):.2g}")
    if {"frozen", "frozen_cls"} <= set(runs):
        print(f"frozen mean vs cls: same prediction on {(preds['frozen'] == preds['frozen_cls']).mean():.1%}")

    best = max(runs, key=lambda r: test[r].mean())
    print(f"\nper-class accuracy, sorted by {best}:")
    print(test.groupby("label")[runs].mean().round(3).sort_values(best), "\n")

    errors = test[~test[best]].assign(pred=preds[best])
    pairs = errors.groupby(["label", "pred"]).size().sort_values(ascending=False)
    print(f"{best}: {len(errors)} errors, most frequent pairs:\n{pairs.head(10)}")
    for label, pred in pairs.head(5).index:
        print(f"\n{label} -> {pred}")
        for text in errors[(errors.label == label) & (errors.pred == pred)].text.head(4):
            print(f"    {text}")


if __name__ == "__main__":
    main()
