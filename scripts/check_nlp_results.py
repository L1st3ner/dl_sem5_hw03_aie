"""Проверка артефактов экспериментов раздела 4.3N.

Запуск: ``python -m scripts.check_nlp_results [--with-dataset]``.
Проверяются конфигурация, метрики, покрытие test и accuracy по CSV.
Флаг ``--with-dataset`` дополнительно сверяет исходные id и метки MASSIVE
и сохраняет тексты ошибочных фраз в ``error_analysis.json``.
Без флага используется только стандартная библиотека Python.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


SCENARIOS = {
    "alarm", "audio", "calendar", "cooking", "datetime", "email", "general",
    "iot", "lists", "music", "news", "play", "qa", "recommendation", "social",
    "takeaway", "transport", "weather",
}
THRESHOLDS = {"scratch": .70, "frozen": .60, "finetune": .85}
EXPECTED_CONFIG = {
    "epochs": 10, "batch_size": 64, "max_len": 64, "pooling": "mean", "seed": 42,
    "tokenizer": "cointegrated/rubert-tiny2", "dataset": "mteb/amazon_massive_scenario/ru",
    "fast": False,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_run(directory: Path, kind: str, test_rows: dict | None = None) -> tuple[dict, list[dict]]:
    for filename in ("metrics.json", "predictions.csv", "loss_curve.png", "confusion_matrix.png"):
        path = directory / filename
        require(path.is_file() and path.stat().st_size > 0, f"Missing or empty artifact: {path}")
        if path.suffix == ".png":
            with path.open("rb") as handle:
                require(handle.read(8) == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {path}")

    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    required_keys = {"train_loss", "val_loss", "val_acc", "test_acc", "test_loss",
                     "num_trainable_params", "total_params", "training_time_sec", "config"}
    require(required_keys <= metrics.keys(), f"{kind}: missing metrics keys {required_keys - metrics.keys()}")
    config = metrics["config"]
    for key, value in EXPECTED_CONFIG.items():
        require(config.get(key) == value, f"{kind}: expected config {key}={value!r}, got {config.get(key)!r}")
    require(config.get("model") == ("scratch" if kind == "scratch" else "pretrained"), f"{kind}: wrong model")
    require(config.get("freeze_backbone") == (kind == "frozen"), f"{kind}: wrong freeze_backbone")
    require(config.get("lr") == (5e-5 if kind == "finetune" else 1e-3), f"{kind}: wrong learning rate")
    for key in ("train_loss", "val_loss", "val_acc"):
        values = metrics[key]
        require(isinstance(values, list) and len(values) == config["epochs"], f"{kind}: wrong {key} length")
        require(all(isinstance(x, (int, float)) and math.isfinite(x) for x in values), f"{kind}: invalid {key}")
        require(all(0 <= x <= 1 for x in values) if key == "val_acc" else all(x >= 0 for x in values), f"{kind}: out-of-range {key}")
    for key in ("test_loss", "test_acc", "training_time_sec"):
        require(isinstance(metrics[key], (int, float)) and math.isfinite(metrics[key]) and metrics[key] >= 0, f"{kind}: invalid {key}")
    require(0 < metrics["num_trainable_params"] <= metrics["total_params"], f"{kind}: invalid parameter counts")
    if kind == "frozen":
        require(metrics["num_trainable_params"] == 5634, "frozen: expected exactly 5,634 trainable head parameters")
    else:
        require(metrics["num_trainable_params"] == metrics["total_params"], f"{kind}: the whole model must be trainable")

    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == ["id", "label", "pred"], f"{kind}: expected CSV header id,label,pred")
        rows = list(reader)
    require(len(rows) == 2974, f"{kind}: expected 2,974 test predictions, got {len(rows)}")
    require(len({row["id"] for row in rows}) == len(rows), f"{kind}: duplicate test ids")
    require(all(row["label"] in SCENARIOS and row["pred"] in SCENARIOS for row in rows), f"{kind}: unknown scenario")
    accuracy = sum(row["label"] == row["pred"] for row in rows) / len(rows)
    require(abs(accuracy - metrics["test_acc"]) <= 1e-6, f"{kind}: accuracy in metrics and predictions does not match")
    require(accuracy >= THRESHOLDS[kind], f"{kind}: test accuracy {accuracy:.4f} below preliminary threshold {THRESHOLDS[kind]:.2f}")
    if test_rows is not None:
        require({row["id"] for row in rows} == set(test_rows), f"{kind}: CSV does not cover the actual test split")
        require(all(row["label"] == test_rows[row["id"]]["label"] for row in rows), f"{kind}: ground-truth labels do not match MASSIVE")
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/nlp"))
    parser.add_argument("--with-dataset", action="store_true", help="Verify actual test ids/labels and save error_analysis.json with texts.")
    args = parser.parse_args()
    test_rows = None
    if args.with_dataset:
        from datasets import load_dataset
        test = load_dataset("mteb/amazon_massive_scenario", "ru", split="test")
        test_rows = {str(row["id"]): row for row in test}

    runs = {}
    failures = []
    for kind in THRESHOLDS:
        try:
            runs[kind] = validate_run(args.results_dir / kind, kind, test_rows)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            failures.append(f"{kind}: {error}")
    if failures:
        for error in failures:
            print(f"FAIL: {error}")
        raise SystemExit(1)

    print("| Запуск | test accuracy | Время, сек | Обучаемых параметров |")
    print("|---|---:|---:|---:|")
    for kind, (metrics, _) in runs.items():
        print(f"| {kind} | {metrics['test_acc']:.6f} | {metrics['training_time_sec']:.1f} | {metrics['num_trainable_params']} |")
    best = max(runs, key=lambda kind: runs[kind][0]["test_acc"])
    errors = [row for row in runs[best][1] if row["label"] != row["pred"]]
    pairs = Counter((row["label"], row["pred"]) for row in errors).most_common(10)
    print(f"\nBest model: {best}; errors: {len(errors)}")
    for pair, count in pairs:
        print(f"  {pair[0]} -> {pair[1]}: {count}")
    if test_rows is not None:
        analysis = {
            "best_run": best,
            "most_common_confusions": [{"label": pair[0], "pred": pair[1], "count": count} for pair, count in pairs],
            "errors": [{**row, "text": test_rows[row["id"]]["text"]} for row in errors],
        }
        output = args.results_dir / "error_analysis.json"
        output.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Error analysis with actual test texts: {output}")
    print("\nAll three runs passed the artifact checks and preliminary accuracy thresholds.")


if __name__ == "__main__":
    main()
