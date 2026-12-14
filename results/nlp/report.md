# Отчет по разделу 4N

Обучение на Apple M4 Pro, GPU через PyTorch MPS. Версии PyTorch 2.15.0 и Transformers 5.22.1. Во всех трех основных запусках 10 эпох, батч 64, максимальная длина 64, mean pooling и seed 42. К каждой команде в таблице добавлял `--device mps --num-workers 0`. Использованы полные официальные сплиты русской части MASSIVE. В train 11 514 фраз, в validation 2 033, в test 2 974.

## Результаты трех запусков

| Запуск | Аргументы `python -m scripts.train_text` | Test accuracy | Порог 4.3N | Время обучения, сек | Обучаемых параметров |
|--------|---------|--------------:|-----------:|--------------------:|---------------------:|
| `scratch` | `--model scratch` | [0.8332](scratch/metrics.json) | 0.70 | 26.3 | 10,997,778 |
| `frozen` | `--model pretrained` | [0.8336](frozen/metrics.json) | 0.60 | 15.6 | 5,634 |
| `finetune` | `--model pretrained --unfreeze-backbone` | [0.8971](finetune/metrics.json) | 0.85 | 54.6 | 29,199,402 |

В файлах предсказаний по 2 974 уникальных ID исходного test. Верных ответов 2 478 у scratch, 2 479 у frozen и 2 668 у finetune. [Scratch](scratch/predictions.csv) · [Frozen](frozen/predictions.csv) · [Finetune](finetune/predictions.csv)

Константный ответ `calendar` дает accuracy 0.1352 на test.

## 1. Влияние предобучения и дообучения

Замороженный ruBERT-tiny2 набрал 0.8336, а свой Transformer с нуля 0.8332. Итоговая разница составляет одну верно классифицированную фразу, хотя в первом случае обучались только 5 634 веса головы. Уже после первой эпохи validation accuracy была 0.7713 у замороженного энкодера и 0.7221 у модели с нуля. После полного дообучения accuracy на test выросла до 0.8971, а test loss снизился с 0.5891 до 0.3923 относительно заморозки. Дообучение позволяет менять сами представления фраз под сценарии MASSIVE. [График scratch](scratch/loss_curve.png) · [График frozen](frozen/loss_curve.png) · [График finetune](finetune/loss_curve.png)

## 2. Ошибки лучшей из трех основных моделей

| Фраза | Верный сценарий | Предсказание |
|-------|-----------------|--------------|
| что такое холодец | `general` | `qa` |
| когда будет день рождения моего друга | `general` | `calendar` |
| ты знаешь математику | `qa` | `general` |

У finetune чаще всего `general` переходит в `qa` (16 фраз) и в `calendar` (14 фраз), а `qa` переходит в `general` 13 раз. Вопрос про холодец выглядит как запрос определения, хотя в разметке это `general`. День рождения можно понять как событие в календаре, но в этой фразе пользователь просто спрашивает дату. Вопрос про математику адресован самому ассистенту, поэтому модель могла прочитать его как разговор. [Матрица ошибок](finetune/confusion_matrix.png) · [Предсказания](finetune/predictions.csv)

## 3. Mean и CLS pooling у замороженного энкодера

Проверил CLS отдельным запуском `python -m scripts.train_text --model pretrained --pooling cls --device mps --num-workers 0`. На test CLS дал 0.8463 против 0.8336 у mean, разница 1.28 процентного пункта. На validation в последнюю эпоху результаты были 0.8313 и 0.8337 соответственно. Mean усредняет состояния всех токенов, кроме паддинга, а CLS берет контекстное состояние первой позиции. Отличие между validation и test показывает, что по одному запуску рано считать CLS стабильно лучше.

## Дополнительный эксперимент с CLS при полном дообучении

Поменял только pooling и сравнил accuracy на validation после десятой эпохи. CLS дал 0.8992 против 0.8913 у mean, поэтому проверил CLS на test. Получилось 0.9011, или 2 680 верных ответов из 2 974. Это на 12 ответов больше, чем у finetune с mean. Результат относится к одному запуску с seed 42.

```bash
python -m scripts.train_text --model pretrained --unfreeze-backbone --pooling cls --device mps --num-workers 0
```

[Метрики CLS](finetune_cls/metrics.json) · [График](finetune_cls/loss_curve.png) · [Матрица ошибок](finetune_cls/confusion_matrix.png) · [Предсказания CLS](finetune_cls/predictions.csv)
