"""Build the report using actual metrics and source test sentences."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from scripts.validate_results import canonical_sha256, validate_run


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "results/nlp"
    dataset = load_dataset("mteb/amazon_massive_scenario", "ru")
    test = dataset["test"]
    texts = {str(row["id"]): row["text"] for row in test}
    manifest = {
        "dataset": "mteb/amazon_massive_scenario", "config": "ru",
        "split_sizes": {split: len(rows) for split, rows in dataset.items()},
        "test_ids_sha256": canonical_sha256([str(i) for i in test["id"]]),
        "test_labels_sha256": canonical_sha256([[str(i), label] for i, label in zip(test["id"], test["label"])]),
        "split_content_sha256": {
            name: canonical_sha256([[str(row["id"]), row["text"], row["label"]] for row in split])
            for name, split in dataset.items()
        },
    }
    (root / "results/dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    names = ["scratch", "frozen", "finetune"]
    if (output / "frozen_cls/metrics.json").exists():
        names.append("frozen_cls")
    metrics = {}
    for name in names:
        validate_run(root, name, manifest)
        metrics[name] = json.loads((output / name / "metrics.json").read_text())
    best = max(["scratch", "frozen", "finetune"], key=lambda name: metrics[name]["test_acc"])
    with (output / best / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        errors = [row for row in csv.DictReader(handle) if row["label"] != row["pred"]]
    pairs = Counter((row["label"], row["pred"]) for row in errors)
    chosen = [next(row for row in errors if (row["label"], row["pred"]) == pair)
              for pair, _ in pairs.most_common(3)]
    examples = [{**row, "text": texts[row["id"]]} for row in chosen]
    (output / "error_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Отчёт по разделу 4N", "", "ИСУ: **474321**. Обучение выполнено на **CPU** (PyTorch, float32).",
             "Все обязательные запуски выполнены на полных сплитах MASSIVE ru: 11 514 / 2 033 / 2 974, без `--fast`.",
             "Параметры: 10 эпох, batch size 64, max_len 64, seed 42, AdamW (weight_decay 0.01), CosineAnnealingLR.",
             "Dropout замороженного энкодера во время обучения головы оставлен активным, как требует условие.", "",
             "## Результаты", "", "| Запуск | test accuracy | Время обучения, с | Обучаемых параметров |",
             "|---|---:|---:|---:|"]
    for name in names:
        m = metrics[name]
        lines.append(f"| `{name}` | {m['test_acc']:.6f} ({m['test_acc']:.2%}) | {m['training_time_sec']:.1f} | {m['num_trainable_params']:,} |")
    baseline = sum(label == "calendar" for label in test["label"]) / len(test)
    lines += ["", f"Константный ответ calendar: {baseline:.6f}. Accuracy во всех строках независимо пересчитана по 2 974 строкам CSV.",
              "Время включает обучение с валидацией; оценка на test и построение графиков идут после таймера. На CPU запуски могут выполняться одновременно, поэтому это измерения данной среды, а не строгий benchmark скорости архитектур.",
              "", "## 1. Почему качество различается?", ""]
    order = sorted(["scratch", "frozen", "finetune"], key=lambda name: metrics[name]["test_acc"], reverse=True)
    scratch, frozen, finetune = (metrics[name] for name in ["scratch", "frozen", "finetune"])
    lines += [f"Получен порядок {' > '.join(order)}: scratch — {scratch['test_acc']:.2%}, frozen — {frozen['test_acc']:.2%}, finetune — {finetune['test_acc']:.2%}.",
              f"У frozen обучаются только {frozen['num_trainable_params']:,} параметра линейной головы: предобученные признаки уже хорошо разделяют сценарии, но сам энкодер под них не меняется.",
              f"Scratch обучает {scratch['num_trainable_params']:,} параметров с нуля и может адаптировать представления к MASSIVE; близкие значения scratch и frozen не означают отсутствия пользы предобучения при других объёмах данных или seed.",
              f"Полное дообучение адаптирует {finetune['num_trainable_params']:,} параметра под целевые классы и получает выигрыш {100 * (finetune['test_acc'] - frozen['test_acc']):.2f} процентного пункта относительно frozen.",
              "На графиках ниже можно сопоставить train/val loss и валидационную accuracy; test не использовался для выбора learning rate, числа эпох или checkpoint.", ""]
    for name in ["scratch", "frozen", "finetune"]:
        lines.append(f"![Train/val loss и val accuracy: {name}]({name}/loss_curve.png)")
    lines += ["", "## 2. Ошибки лучшей модели", "", f"Лучшая обязательная модель: **{best}**; ошибок на test: {len(errors)} из 2 974.",
              "Самые частые направленные пары ошибок: " + "; ".join(f"{a} → {b}: {count}" for (a, b), count in pairs.most_common(3)) + ".",
              "", "| ID | Фраза из test | Верный сценарий | Предсказание | Почему сценарии похожи |", "|---|---|---|---|---|"]
    explanations = {
        "6301": "Форма «что такое …» похожа на запрос определения (qa), хотя исходная метка этой фразы — general.",
        "6213": "Запрос о встречах на сегодня напрямую связан с календарём; в исходном датасете эта формулировка отнесена к general.",
        "13199": "Вопрос о том, знает ли ассистент математику, звучит как свободный диалог о его возможностях, хотя исходная метка — qa.",
    }
    for row in examples:
        text = row["text"].replace("|", "\\|").replace("\n", " ")
        explanation = explanations.get(row["id"], "Короткая формулировка допускает разные трактовки намерения; сравниваются исходная метка и предсказание модели.")
        lines.append(f"| {row['id']} | {text} | {row['label']} | {row['pred']} | {explanation} |")
    lines += ["", "Пары и примеры извлечены из predictions.csv и сопоставлены с исходными текстами по id",
              "Здесь заметно пересечение general (свободный диалог), qa (вопросы о фактах) и calendar (встречи и события): похожие формулировки могут иметь разные исходные метки.",
              "Коротким фразам часто не хватает контекста; в таблице приведены объяснения трёх ошибок, при этом метки исходного датасета сохранены без исправлений.",
              f"![Матрица ошибок лучшей модели]({best}/confusion_matrix.png)", "", "## 3. Mean и CLS у замороженной модели", ""]
    if "frozen_cls" in metrics:
        cls = metrics["frozen_cls"]
        difference = 100 * (cls["test_acc"] - frozen["test_acc"])
        lines += [f"Дополнительный полный запуск frozen_cls дал {cls['test_acc']:.2%} против {frozen['test_acc']:.2%} у mean, разница CLS − mean: {difference:+.2f} процентного пункта.",
                  "В обоих запусках одинаковые данные, seed, оптимизатор, learning rate, 10 эпох и замороженный rubert-tiny2; меняется только pooling.",
                  "Mean усредняет скрытые состояния настоящих токенов, включая специальные токены, но исключая паддинг; CLS берёт только hidden[:, 0].",
                  "У rubert-tiny2 вектор CLS предназначен для представления предложений, поэтому стратегия pooling взаимодействует с предобучением энкодера.",
                  "При замороженном энкодере голова не может переучить способ агрегации; итог следует проверять экспериментом, а один seed не доказывает превосходство для всех задач.",
                  "![Дополнительный запуск CLS](frozen_cls/loss_curve.png)"]
    else:
        lines += ["Дополнительный запуск CLS не выполнялся; численного результата для него нет.",
                  "Mean агрегирует все настоящие токены, а CLS использует только первый; без дообучения энкодера качество зависит от его предобучения."]
    lines += ["", "## Воспроизведение", "", "```bash",
              "python -m scripts.train_text --model scratch --num-workers 0",
              "python -m scripts.train_text --model pretrained --num-workers 0",
              "python -m scripts.train_text --model pretrained --unfreeze-backbone --num-workers 0",
              "python -m scripts.train_text --model pretrained --pooling cls --num-workers 0",
              "python -m scripts.build_nlp_report",
              "python -m scripts.validate_results --check-source", "```", "",
              "По четыре обязательных файла каждого запуска сохранены рядом с этим отчётом; дополнительно сохранены логи обучения.",
              "Датасет и веса моделей в комплект сдачи не включены. В ноутбуке результаты и графики уже сохранены; для их просмотра повторное обучение не требуется."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report built: {output / 'report.md'}")


if __name__ == "__main__":
    main()
