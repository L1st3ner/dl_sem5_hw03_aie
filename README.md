# ДЗ 3. Transformer: классификация текста и изображений

**ИСУ: 465430.** Бонус — **B1 (`b1_drift`)**. Реализованы разделы 1–3,
4.1–4.3 (ViT), 4.1N–4.3N (NLP) и B1.1–B1.3.

Условия: [общая часть](docs/homework.md), [NLP](docs/homework_nlp.md),
[B1](docs/bonus/b1_drift.md). Исходный репозиторий задания:
[L1st3ner/dl_sem5_hw03_aie](https://github.com/L1st3ner/dl_sem5_hw03_aie).

## Структура решения

| Задания | Реализация |
|---|---|
| 1.1–1.2: BPE и SMILES-токенизация | [modules/tokenization.py](modules/tokenization.py) |
| 1.3–1.5: позиционные кодировки, padding, эмбеддинги | [modules/embeddings.py](modules/embeddings.py) |
| 2.1–2.2: scaled dot-product и multi-head attention | [modules/attention.py](modules/attention.py) |
| 3.1–3.2: pre-norm Transformer encoder | [modules/transformer.py](modules/transformer.py) |
| 4.1: проекция патчей изображения | [modules/vit.py](modules/vit.py) |
| 4.2: EuroSAT, предобученная ViT и обучение | [scripts/train_vit.py](scripts/train_vit.py) |
| 4.3: обучение и результаты ViT | [метрики](results/metrics.json), [матрица ошибок](results/confusion_matrix.png) |
| 4.1N: классификатор на собственном энкодере | [modules/text_classifier.py](modules/text_classifier.py) |
| 4.2N: загрузка данных, rubert-tiny2, цикл обучения | [scripts/train_text.py](scripts/train_text.py) |
| 4.3N: результаты и анализ | [results/nlp/report.md](results/nlp/report.md) |
| B1.1–B1.3: метрики, извлечение эмбеддингов, детектор | [bonus/b1_drift](bonus/b1_drift/) |

## Эксперименты с MASSIVE

MASSIVE (ru), 18 сценариев. Все три режима обучены на полном train в течение
10 эпох с batch size 64, max_len 64, mean pooling и seed 42.
Обучение выполнено на CPU Mac с Apple Silicon; num_workers=0.

| Режим | Test accuracy | Время обучения, сек | Обучаемых параметров |
|---|---:|---:|---:|
| scratch | 83.73% | 56.9 | 10 997 778 |
| frozen | 83.39% | 61.2 | 5 634 |
| finetune | 89.68% | 189.8 | 29 199 402 |

В каждой папке `results/nlp/{scratch,frozen,finetune}/` находятся
`metrics.json`, `loss_curve.png`, `confusion_matrix.png` и `predictions.csv`.
Каждый CSV содержит 2 974 уникальных test id; accuracy по CSV совпадает
с метриками с точностью 1e-6.
Подробное сравнение, графики и три примера ошибок включены в
[отчёт](results/nlp/report.md).

## Эксперимент с EuroSAT

Предобученная `vit_tiny_patch16_224`, 10 классов. Энкодер заморожен,
обучается линейная голова. Использованы полные сплиты train/validation/test:
16 200 / 5 400 / 5 400 изображений. Настройки: 10 эпох, batch size 64,
изображения 224×224, AdamW с lr=1e-3 и weight_decay=0.01,
CosineAnnealingLR с T_max=10, seed 42, CPU, num_workers=0.
Версии библиотек: PyTorch 2.14.1, torchvision 0.29.1, timm 1.0.30.

| Test accuracy | Test loss | Время обучения, сек | Обучаемых параметров | Всего параметров |
|---:|---:|---:|---:|---:|
| 93.59% | 0.192514 | 1328.3 | 1 930 | 5 526 346 |

Артефакты: [метрики](results/metrics.json),
[кривые обучения](results/loss_curve.png),
[матрица ошибок](results/confusion_matrix.png),
[веса модели](results/model.pt).

Повторная оценка сохранённой модели дала 5 054 правильных ответа из 5 400
и ту же accuracy, что указана в `metrics.json`.
Самая частая путаница — River → Highway (31 ошибка) и Highway → River
(22 ошибки): оба класса часто представлены узкими протяжёнными объектами
на фоне растительности. PermanentCrop → HerbaceousVegetation встречается
18 раз; эти типы растительного покрова могут иметь близкие цвет и текстуру
на исходных RGB-снимках 64×64, а увеличение до 224×224 не добавляет деталей.

## Окружение и воспроизведение

Python 3.13. Зависимости для macOS перечислены в
[requirements-nlp-macos.txt](requirements-nlp-macos.txt).
Установка в виртуальное окружение:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-nlp-macos.txt
```

Токенизатор, датасет и предобученные веса загружаются основным скриптом
при первом запуске и затем используются из кэша `.cache/huggingface`.

Воспроизведение трёх полных экспериментов с настройками отчёта:

```bash
export HF_HOME="$PWD/.cache/huggingface"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"

python -m scripts.train_text --model scratch --device cpu --num-workers 0
python -m scripts.train_text --model pretrained --device cpu --num-workers 0
python -m scripts.train_text --model pretrained --unfreeze-backbone --device cpu --num-workers 0
```

Команды выполняются последовательно. Параметр `--device mps` позволяет
использовать доступный Apple GPU; результаты в отчёте получены на CPU.
Веса NLP-моделей в артефакты не сохраняются.

Воспроизведение эксперимента с EuroSAT в том же окружении:

```bash
python -m scripts.train_vit --epochs 10 --batch-size 64 --lr 1e-3 --img-size 224 --seed 42 --device cpu --num-workers 0
```

Результаты ViT записываются непосредственно в `results/`, включая
`model.pt`; результаты NLP находятся отдельно в `results/nlp/`.

## Проверки

```bash
python -m pytest -q
python -m scripts.check_nlp_results --with-dataset
```

Пройдены 80 локальных тестов. Проверяются токенизация, позиционные кодировки,
маски, градиенты, совпадение attention и encoder-блока с PyTorch,
заморозка параметров, воспроизводимость обучения и численные свойства B1.
Для CV проверяются проекция патчей по независимой формуле, преобразования
изображений, загрузчики EuroSAT и цикл обучения классификатора.
Изолированные тесты загрузчиков и предобученного классификатора используют
небольшие тестовые HF-объекты и не требуют скачивания модели.

Валидатор результатов сверяет конфигурацию, длины историй, test id и метки,
accuracy по CSV и пороги качества. Анализ ошибок с текстами test сохраняется
в [results/nlp/error_analysis.json](results/nlp/error_analysis.json).
Без `--with-dataset` валидатор использует только стандартную библиотеку Python.

Сокращённая проверка трёх режимов на 512/256/256 примерах:

```bash
python -m scripts.train_text --model scratch --fast --device cpu --num-workers 0 --run-name smoke_scratch
python -m scripts.train_text --model pretrained --fast --device cpu --num-workers 0 --run-name smoke_frozen
python -m scripts.train_text --model pretrained --unfreeze-backbone --fast --device cpu --num-workers 0 --run-name smoke_finetune
```

Её артефакты сохраняются отдельно в `results/nlp/smoke_*/` и не входят
в результаты полных экспериментов. Бонус B1 проверяется тестами без обучения;
описание реализации приведено в [docs/bonus/README.md](docs/bonus/README.md).
