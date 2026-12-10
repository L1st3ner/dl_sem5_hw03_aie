"""Проверка сохранённых результатов обучения NLP-моделей."""

import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path


SCENARIOS = [
    "alarm", "audio", "calendar", "cooking", "datetime", "email",
    "general", "iot", "lists", "music", "news", "play", "qa",
    "recommendation", "social", "takeaway", "transport", "weather",
]

THRESHOLDS = {
    "scratch": 0.70,
    "frozen": 0.60,
    "finetune": 0.85,
}

REQUIRED_KEYS = {
    "train_loss", "val_loss", "val_acc", "test_acc", "test_loss",
    "num_trainable_params", "total_params", "training_time_sec", "config",
}


def canonical_sha256(value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def check_config(config, name):
    check(config.get("fast") is False, f"{name}: fast runs cannot be submitted")

    expected = {
        "epochs": 10,
        "batch_size": 64,
        "max_len": 64,
        "seed": 42,
        "dataset": "mteb/amazon_massive_scenario/ru",
        "tokenizer": "cointegrated/rubert-tiny2",
        "run_name": name,
        "model": "pretrained",
        "freeze_backbone": False,
        "pooling": "mean",
        "lr": 0.001,
    }

    if name == "scratch":
        expected["model"] = "scratch"
    if name in ("frozen", "frozen_cls"):
        expected["freeze_backbone"] = True
    if name.endswith("_cls"):
        expected["pooling"] = "cls"
    if name == "finetune":
        expected["lr"] = 0.00005

    for key, value in expected.items():
        actual = config.get(key)
        check(actual == value, f"{name}: incorrect {key}={actual!r}")


def check_metrics(metrics, name):
    epochs = metrics["config"]["epochs"]

    for key in ["train_loss", "val_loss", "val_acc"]:
        values = metrics[key]
        check(len(values) == epochs, f"{name}: {key} length differs from epochs")

        for value in values:
            check(isinstance(value, (int, float)), f"{name}: invalid {key}")
            check(math.isfinite(value), f"{name}: nonfinite history values")
            if key == "val_acc":
                check(0 <= value <= 1, f"{name}: invalid history values")
            else:
                check(value >= 0, f"{name}: invalid history values")

    for key in ["test_loss", "training_time_sec"]:
        value = metrics[key]
        check(isinstance(value, (int, float)), f"{name}: invalid {key}")
        check(math.isfinite(value) and value > 0, f"{name}: invalid {key}")

    check(0 <= metrics["test_acc"] <= 1, f"{name}: invalid test accuracy")

    trainable = metrics["num_trainable_params"]
    total = metrics["total_params"]
    check(0 < trainable <= total, f"{name}: invalid parameters")

    if name in ("frozen", "frozen_cls"):
        check(trainable == 5634, f"{name}: backbone should be frozen")
    else:
        check(trainable == total, f"{name}: model should train fully")


def check_predictions(directory, name, manifest):
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        check(reader.fieldnames == ["id", "label", "pred"], f"{name}: incorrect CSV header")
        rows = list(reader)

    check(len(rows) == 2974, f"{name}: predictions must cover all 2974 test examples")

    ids = []
    labels = []
    correct = 0

    for row in rows:
        ids.append(row["id"])
        labels.append([row["id"], row["label"]])
        check(row["label"] in SCENARIOS, f"{name}: unknown class names")
        check(row["pred"] in SCENARIOS, f"{name}: unknown class names")

        if row["label"] == row["pred"]:
            correct += 1

    check(len(set(ids)) == len(rows), f"{name}: duplicate test IDs")
    check(canonical_sha256(ids) == manifest["test_ids_sha256"],
          f"{name}: test coverage/order does not match the source dataset")
    check(canonical_sha256(labels) == manifest["test_labels_sha256"],
          f"{name}: labels do not match the source dataset")

    accuracy = correct / len(rows)
    return accuracy, len(rows)


def check_charts(directory, name):
    for filename in ["loss_curve.png", "confusion_matrix.png"]:
        data = (directory / filename).read_bytes()
        check(data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 1024,
              f"{name}: invalid PNG {filename}")
        width, height = struct.unpack(">II", data[16:24])
        check(width >= 600 and height >= 400, f"{name}: chart dimensions too small")


def validate_run(root: Path, name: str, manifest: dict) -> dict:
    directory = root / "results" / "nlp" / name
    metrics = read_json(directory / "metrics.json")

    for key in REQUIRED_KEYS:
        check(key in metrics, f"{name}: missing metric key {key}")

    check_config(metrics["config"], name)
    check_metrics(metrics, name)
    accuracy, row_count = check_predictions(directory, name, manifest)
    check(abs(accuracy - metrics["test_acc"]) <= 1e-6,
          f"{name}: CSV accuracy differs from metrics.json")
    check_charts(directory, name)

    threshold = THRESHOLDS.get(name)
    if threshold is not None:
        check(accuracy >= threshold,
              f"{name}: accuracy {accuracy:.4f} below threshold {threshold}")

    return {
        "test_acc": accuracy,
        "rows": row_count,
        "epochs": metrics["config"]["epochs"],
        "fast": False,
        "threshold": threshold,
        "passed": True,
    }


def validate_all(root: Path, check_source: bool = False) -> dict:
    manifest = read_json(root / "results" / "dataset_manifest.json")
    source_checked = False

    if check_source:
        from datasets import load_dataset

        dataset = load_dataset("mteb/amazon_massive_scenario", "ru")
        test = dataset["test"]
        ids = [str(value) for value in test["id"]]
        labels = [[str(i), label] for i, label in zip(test["id"], test["label"])]

        check(canonical_sha256(ids) == manifest["test_ids_sha256"], "Source test IDs changed")
        check(canonical_sha256(labels) == manifest["test_labels_sha256"], "Source test labels changed")
        source_checked = True

    names = list(THRESHOLDS)
    cls_metrics = root / "results" / "nlp" / "frozen_cls" / "metrics.json"
    if cls_metrics.exists():
        names.append("frozen_cls")

    runs = {}
    for name in names:
        runs[name] = validate_run(root, name, manifest)

    check((root / "results" / "nlp" / "report.md").is_file(), "Missing NLP report")

    return {
        "passed": True,
        "source_dataset_checked": source_checked,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-source", action="store_true",
                        help="Also compare with the Hugging Face dataset")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    summary = validate_all(root, args.check_source)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
