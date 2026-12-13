import csv
import json
from collections import Counter
from pathlib import Path
from textwrap import dedent

from datasets import load_dataset

from scripts.train_text import DATASET_CONFIG, DATASET_NAME

#ваш код
ROOT = Path("results/nlp")
RUNS = {
    "scratch": "--model scratch",
    "frozen": "--model pretrained",
    "finetune": "--model pretrained --unfreeze-backbone",
}
TOPICS = {
    "alarm": "будильники", "audio": "громкость", "calendar": "события и напоминания",
    "cooking": "приготовление еды", "datetime": "дату и время", "email": "почту и контакты",
    "general": "разговор с ассистентом", "iot": "управление устройствами",
    "lists": "списки покупок и дел", "music": "текущую музыку и настройки плеера",
    "news": "новости", "play": "запуск воспроизведения", "qa": "поиск фактов",
    "recommendation": "советы и подборки", "social": "соцсети",
    "takeaway": "заказ еды", "transport": "поездки и расписания", "weather": "погоду",
}
PAIR_REASONS = {
    frozenset(("music", "play")): "В обоих сценариях речь часто о песне или исполнителе. Граница проходит между просьбой включить трек и вопросом о том, что уже играет.",
    frozenset(("general", "qa")): "Оба сценария выглядят как обычные вопросы к ассистенту. Чтобы их различить, важно понять, просит ли человек сообщить факт или просто поговорить.",
    frozenset(("calendar", "datetime")): "В обоих сценариях встречаются слова про даты и время. У календаря обычно есть конкретное событие, о котором спрашивает пользователь.",
    frozenset(("calendar", "alarm")): "В обоих сценариях часто звучит просьба напомнить о чём-то к определённому времени. Отличие в том, нужно ли поставить будильник или записать событие.",
    frozenset(("recommendation", "qa")): "Совет и справочный вопрос могут начинаться одинаково. Разница в том, нужен ли пользователю конкретный факт или предложение, из которого можно выбрать.",
    frozenset(("recommendation", "calendar")): "Запросы про события часто содержат место или дату. Нужно уловить, ищет ли пользователь мероприятие или спрашивает о записи в своём календаре.",
    frozenset(("qa", "news")): "В обоих сценариях могут упоминаться одни и те же люди и события. Для новостей важен запрос на свежую информацию, а для справочного вопроса достаточно определённого факта.",
    frozenset(("cooking", "takeaway")): "И рецепт, и заказ еды могут начинаться с названия блюда. Сценарий зависит от того, хочет пользователь приготовить его или заказать.",
    frozenset(("audio", "music")): "Настройки громкости и управление музыкой используют похожие команды. Нужно понять, меняется ли звук устройства или действие относится к текущей композиции.",
    frozenset(("lists", "calendar")): "Оба сценария могут звучать как просьба что-то записать или показать. Смысл зависит от того, есть ли у записи дата или она относится к списку дел.",
}


def read_results(run):
    folder = ROOT / run
    metrics = json.loads((folder / "metrics.json").read_text())
    if metrics["config"]["fast"] or metrics["config"]["epochs"] != 10:
        raise ValueError(f"{run}: для отчёта нужен полный запуск на 10 эпох")
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    ids = {row["id"] for row in predictions}
    correct = sum(row["label"] == row["pred"] for row in predictions)
    if len(predictions) != len(ids) or len(ids) != 2974:
        raise ValueError(f"{run}: неверное покрытие теста")
    if abs(correct / len(predictions) - metrics["test_acc"]) > 1e-6:
        raise ValueError(f"{run}: accuracy расходится с predictions.csv")
    return metrics, predictions


def make_report(device):
    results = {run: read_results(run) for run in RUNS}
    metrics = {run: result[0] for run, result in results.items()}
    ranking = sorted(RUNS, key=lambda run: metrics[run]["test_acc"], reverse=True)
    best = ranking[0]

    test = load_dataset(DATASET_NAME, DATASET_CONFIG, split="test")
    test_by_id = {str(row["id"]): row for row in test}
    for run, (_, predictions) in results.items():
        if {row["id"] for row in predictions} != test_by_id.keys():
            raise ValueError(f"{run}: id строк не совпали с тестовой выборкой")
        if any(row["label"] != test_by_id[row["id"]]["label"] for row in predictions):
            raise ValueError(f"{run}: метки не совпали с тестовой выборкой")

    prediction_errors = [row for row in results[best][1] if row["label"] != row["pred"]]
    pairs = Counter((row["label"], row["pred"]) for row in prediction_errors)
    frequent_pairs = pairs.most_common(3)
    error_examples = []
    explanations = []
    for (actual, predicted), count in frequent_pairs:
        example = next(
            row for row in prediction_errors if (row["label"], row["pred"]) == (actual, predicted)
        )
        phrase = test_by_id[example["id"]]["text"].replace("|", "&#124;").replace("\n", " ")
        error_examples.append(f"| {phrase} | `{actual}` | `{predicted}` |")
        explanation = PAIR_REASONS.get(frozenset((actual, predicted)))
        if explanation is None:
            explanation = (
                f"У этих меток разные темы — {TOPICS[actual]} и {TOPICS[predicted]}. "
                "По одной матрице ошибок трудно сказать, что именно в формулировке сбило модель."
            )
        explanations.append(f"`{actual}` → `{predicted}` ({count}). {explanation}")

    table = []
    for run, command in RUNS.items():
        row = metrics[run]
        table.append(
            f"| `{run}` | `{command}` | {row['test_acc']:.4f} | "
            f"{row['training_time_sec']:.1f} | {row['num_trainable_params']:,} |"
        )
    order = " → ".join(f"`{run}` ({metrics[run]['test_acc']:.4f})" for run in ranking)
    curves = ", ".join(f"[`{run}`]({run}/loss_curve.png)" for run in RUNS)
    if best == "finetune":
        tuning = (
            "В этом прогоне лучше всего сработало полное дообучение: градиент менял и голову, "
            "и сами признаки, по которым она различает сценарии."
        )
    else:
        tuning = (
            "Полное дообучение тоже позволяет подстроить признаки под сценарии, "
            "но в этом прогоне максимальная accuracy получилась в другом режиме."
        )
    answer_one = (
        f"На тесте модели расположились так: {order}. "
        "Случайно инициализированный энкодер учит и эмбеддинги, и классификацию с нуля по коротким размеченным фразам. "
        "У frozen уже есть признаки из предобучения на русском тексте, а голова учится использовать их для 18 сценариев. "
        f"{tuning} Разница между frozen и scratch составила "
        f"{100 * (metrics['frozen']['test_acc'] - metrics['scratch']['test_acc']):+.1f} п. п., "
        f"между finetune и frozen — {100 * (metrics['finetune']['test_acc'] - metrics['frozen']['test_acc']):+.1f} п. п. "
        f"Графики обучения: {curves}."
    )

    cls_result = ROOT / "frozen_cls" / "metrics.json"
    cls_accuracy = ""
    if cls_result.exists():
        cls_metrics, _ = read_results("frozen_cls")
        cls_accuracy = f"{cls_metrics['test_acc']:.4f}"
        comparison = (
            f"В эксперименте accuracy с mean была {metrics['frozen']['test_acc']:.4f}, "
            f"а с cls — {cls_accuracy}."
        )
    else:
        comparison = "Порядок по качеству заранее неизвестен: его можно проверить на тех же разбиениях и с теми же настройками."
    answer_three = (
        "Mean берёт средний вектор по всем токенам фразы, исключая паддинг. "
        "CLS берёт скрытое состояние первого токена, которое через внимание тоже получает информацию от остальных токенов. "
        "Когда энкодер заморожен, голова не может изменить то, как в этом векторе собрана информация о фразе. "
        f"{comparison}"
    )

    if error_examples:
        example_table = "| Фраза | Верный сценарий | Предсказание |\n|---|---|---|\n" + "\n".join(error_examples)
        answer_two = "Наиболее частые ошибки видны на [матрице ошибок](" + best + "/confusion_matrix.png). "
        answer_two += " ".join(explanations)
    else:
        example_table = ""
        answer_two = "На тестовой выборке у лучшей модели нет ошибочных предсказаний."

    report = dedent("""\
        # Отчет по разделу 4N

        Где обучали (Colab T4 / свой GPU / CPU): {device}

        ## Результаты трех запусков

        Все числа берите из `results/nlp/<run>/metrics.json`: test accuracy = `test_acc`, время = `training_time_sec`, обучаемые параметры = `num_trainable_params`.

        | Запуск | Команда | test accuracy | Время обучения, сек | Обучаемых параметров |
        |--------|---------|--------------:|--------------------:|---------------------:|
        {table}

        Для сравнения: если всегда отвечать calendar, accuracy на test будет 0.135.

        ## Вопросы

        ### 1. Почему порядок качества у трех запусков именно такой? Что дает предобучение и что дает дообучение всего энкодера?

        **Ответ:** {answer_one}

        ### 2. Какие сценарии лучшая модель путает чаще всего (по confusion matrix)? 2-3 примера ошибочных фраз из test (`predictions.csv`) и почему они похожи

        Лучшая модель: `{best}`

        {example_table}

        **Ответ:** {answer_two}

        ### 3. Что изменится, если поменять pooling mean <-> cls у замороженной модели?

        Проверка по желанию: `python -m scripts.train_text --model pretrained --pooling cls` (результаты в `results/nlp/frozen_cls/`). test accuracy с `cls`, если запускали: {cls_accuracy}

        **Ответ:** {answer_three}
        """).format(
            device=device, table="\n".join(table), best=best, example_table=example_table,
            answer_one=answer_one, answer_two=answer_two, answer_three=answer_three,
            cls_accuracy=cls_accuracy,
        )
    (ROOT / "report.md").write_text(report, encoding="utf-8")
    return report, best
