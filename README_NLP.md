# NLP-вариант раздела 4

Раздел 4N заменяет классификацию изображений с ViT задачей классификации
русскоязычных запросов голосовому ассистенту. Общие разделы 1–3 сохраняются.
Датасет — MASSIVE (ru), 18 сценариев; токенизатор во всех режимах —
`cointegrated/rubert-tiny2`.

Исходные требования: [docs/homework_nlp.md](docs/homework_nlp.md).
Навигация по реализации и воспроизведение: [README.md](README.md).

## Реализация

| Задание | Файл | Содержание |
|---|---|---|
| 4.1N | [modules/text_classifier.py](modules/text_classifier.py) | Masked mean pooling и TextClassifier на собственном TransformerEncoder |
| 4.2N | [scripts/train_text.py](scripts/train_text.py) | MASSIVE DataLoader, предобученный классификатор, заморозка, AdamW и cosine scheduler |
| 4.3N | [results/nlp/report.md](results/nlp/report.md) | Три полных эксперимента, метрики, графики и анализ ошибок |

Поддерживаются mean pooling и CLS pooling. При mean pooling учитываются
позиции с `attention_mask=True`; пустая строка даёт нулевой вектор.
В режиме frozen обучается только линейная голова, а dropout энкодера
остаётся активным во время обучения. В режиме finetune обучаются все параметры.

## Эксперименты

| Режим | Аргументы scripts.train_text | Test accuracy | Артефакты |
|---|---|---:|---|
| scratch | `--model scratch` | 83.73% | [scratch](results/nlp/scratch/) |
| frozen | `--model pretrained` | 83.39% | [frozen](results/nlp/frozen/) |
| finetune | `--model pretrained --unfreeze-backbone` | 89.68% | [finetune](results/nlp/finetune/) |

Общие настройки: `--epochs 10 --batch-size 64 --max-len 64 --pooling mean
--seed 42 --device cpu --num-workers 0`. Learning rate: 1e-3 для scratch
и frozen, 5e-5 для finetune. Каждый набор артефактов содержит метрики,
кривые обучения, матрицу ошибок и предсказания для всего test.

Локальное воспроизведение описано в основном README. Ноутбук
[dl_sem5_hw03_aie_nlp.ipynb](dl_sem5_hw03_aie_nlp.ipynb) содержит
альтернативный запуск в Colab с GPU.

## Детекция дрифта эмбеддингов

В B1 реализованы MMD с RBF-ядром, косинусное расстояние между центроидами,
sliced Wasserstein distance, извлечение представлений из TransformerEncoder
и детектор со скользящим окном. Формулы, особенности реализации и тесты
описаны в [docs/bonus/README.md](docs/bonus/README.md).
