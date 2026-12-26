# ДЗ 3, NLP-вариант (4N)

Классификация русскоязычных фраз MASSIVE по 18 сценариям голосового ассистента.

## Локальный запуск

Из корня проекта в окружении Python 3.13:

```bash
python -m pip install -r requirements-nlp-cpu.txt
python -m scripts.train_text --model scratch --num-workers 0
python -m scripts.train_text --model pretrained --num-workers 0
python -m scripts.train_text --model pretrained --unfreeze-backbone --num-workers 0
```

Первый запуск загружает русскую часть MASSIVE и токенизатор, а первый запуск с `--model pretrained` ещё и веса RuBERT-tiny2. На Mac с доступным GPU Apple можно передать `--device mps`. Для быстрой проверки добавьте `--fast --run-name smoke`.

В Colab откройте `dl_sem5_hw03_aie_nlp.ipynb`, выберите GPU и загрузите ZIP проекта. Итоговая ячейка скачивает архив с артефактами.

## Результаты

Полные запуски сохраняются в `results/nlp/scratch/`, `results/nlp/frozen/` и `results/nlp/finetune/`. В каждой папке лежат метрики, графики и предсказания для всех 2 974 фраз тестовой выборки. Сравнение моделей и разбор ошибок находятся в [отчёте](results/nlp/report.md).
