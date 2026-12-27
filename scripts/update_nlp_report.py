"""Refresh the NLP report from full runs and the actual test split."""
import csv
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1] / "results" / "nlp"
MODES = ("scratch", "frozen", "finetune")
THRESHOLDS = dict(zip(MODES, (0.70, 0.60, 0.85)))
COMMANDS = {
    "scratch": "--model scratch --num-workers 0",
    "frozen": "--model pretrained --num-workers 0",
    "finetune": "--model pretrained --unfreeze-backbone --num-workers 0",
}


def main():
    metrics = {}
    predictions = {}
    common_ids = None
    for mode in MODES:
        folder = ROOT / mode
        m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        with (folder / "predictions.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        ids = {row["id"]: row["label"] for row in rows}
        if len(rows) != len(ids) or len(ids) != 2974:
            raise ValueError(f"{mode}: expected 2974 unique test IDs")
        if common_ids is not None and ids != common_ids:
            raise ValueError(f"{mode}: mismatching test IDs/labels")
        common_ids = ids
        acc = sum(row["label"] == row["pred"] for row in rows) / len(rows)
        if abs(acc - m["test_acc"]) > 1e-6 or acc < THRESHOLDS[mode] or m["config"]["fast"]:
            raise ValueError(f"{mode}: invalid/incomplete results, accuracy={acc}")
        metrics[mode] = m
        predictions[mode] = rows
    best = max(MODES, key=lambda mode: metrics[mode]["test_acc"])
    errors = [row for row in predictions[best] if row["label"] != row["pred"]]
    confusions = Counter((row["label"], row["pred"]) for row in errors)
    ds = load_dataset("mteb/amazon_massive_scenario", "ru")["test"]
    real = {str(row["id"]): row for row in ds}
    if set(real) != set(common_ids) or any(str(real[i]["label"]) != label for i, label in common_ids.items()):
        raise ValueError("Predictions do not match test split")
    lines = [
        "# Отчет по разделу 4N",
        "",
        "Все три запуска выполнены на полном русском MASSIVE (11 514 / 2 033 / 2 974 фразы). "
        "Использованы rubert-tiny2 tokenizer, mean pooling, 10 эпох, batch size 64, max length 64 и seed 42. "
        "Времена могут отличаться из-за окружения и устройства.",
        "",
        "## Результаты",
        "",
        "| Запуск | Аргументы | Test accuracy | Время обучения, с | Обучаемые параметры | Порог |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        m = metrics[mode]
        lines.append(f"| {mode} | `{COMMANDS[mode]}` | {m['test_acc']:.2%} | {m['training_time_sec']:.1f} | {m['num_trainable_params']:,} | {THRESHOLDS[mode]:.0%} |")
    lines += [
        "",
        "Accuracy пересчитана по 2974 уникальным test ID каждого запуска; CSV и метрики совпадают.",
        "",
        "## 1. Влияние предобучения и дообучения",
        "",
        f"Лучший результат у {best} ({metrics[best]['test_acc']:.2%}). "
        f"Scratch получил {metrics['scratch']['test_acc']:.2%}, frozen — {metrics['frozen']['test_acc']:.2%}, "
        f"finetune — {metrics['finetune']['test_acc']:.2%}. "
        "Предобученный frozen-энкодер дает готовые языковые признаки, но оптимизирует только голову; "
        "finetune позволяет адаптировать весь энкодер под сценарии MASSIVE, а scratch учит представления с нуля. "
        f"Разница finetune и frozen составляет {(metrics['finetune']['test_acc']-metrics['frozen']['test_acc'])*100:+.2f} п.п.; "
        "один seed не позволяет оценить устойчивость разницы.",
        "",
        "## 2. Ошибки лучшей модели",
        "",
        f"Анализ модели {best} по [матрице ошибок]({best}/confusion_matrix.png). "
        "Частые пары (верный → предсказанный): " + ", ".join(f"{a} → {b} ({n})" for (a,b),n in confusions.most_common(3)) + ".",
        "",
        "| ID | Фраза | Верный сценарий | Предсказание |",
        "|---|---|---|---|",
    ]
    for pair, _ in confusions.most_common(3):
        row = next(r for r in errors if (r["label"], r["pred"]) == pair)
        text = str(real[row["id"]]["text"]).replace("|", "/").replace("\n", " ")
        lines.append(f"| {row['id']} | {text} | {row['label']} | {row['pred']} |")
    lines += [
        "",
        "Короткие реплики часто не содержат достаточно контекста для определения намерения; общие вопросы "
        "и запросы фактов пересекаются по лексике, а упоминания событий, времени или действий могут вести к соседнему сценарию. "
        "Конкретные пары и примеры выше показывают, где модель ошибается, но не доказывают причину ошибочного решения.",
        "",
        "## 3. Mean и CLS pooling",
        "",
        "Mean pooling усредняет скрытые состояния настоящих токенов, а CLS pooling берет только первую позицию. "
        "CLS может учитывать всю реплику через attention, но качество зависит от того, как этот вектор сформирован при предобучении. "
        "У frozen-модели backbone не адаптируется, поэтому классификационная голова может использовать лишь имеющиеся признаки. "
        "Замена pooling может изменить разделимость классов; без отдельного эксперимента направление изменения accuracy неизвестно.",
        "",
    ]
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Updated report.md from actual predictions and metrics.")


if __name__ == "__main__":
    main()
