# ДЗ3. CV и дистилляция ViT

Основной ноутбук: [dl_sem5_hw03_aie.ipynb](dl_sem5_hw03_aie.ipynb).
Выполнены разделы 1-4 и бонус B2. В `student.json` указан ИСУ `467677`.
Исходные условия находятся в `docs`, версия шаблона записана в `TEMPLATE_SOURCE.json`.

Все три обучения выполнены на RTX 3060 по 10 эпох. Ноутбук сохранён с результатами
и интерпретациями. В `results` находятся метрики, графики и веса учителя,
а в `results/bonus/b2_distillation` находятся результаты ученика и baseline.
Дополнительные результаты содержат разбор ошибок и измерения скорости.

## Запуск

Установи зависимости из `requirements-gpu.txt` или `requirements-cpu.txt`.
Точные версии использованного окружения указаны в `requirements-local.txt`
и `results/environment.json`.

Открой ноутбук из корня репозитория и выполни ячейки последовательно.
При `RUN_TRAINING=False` ноутбук использует готовые результаты.
Для нового обучения выстави `RUN_TRAINING=True`.
Данные и скачанные предобученные веса сохраняются в локальный `data/huggingface`.

Для отдельного запуска из корня репозитория:

```bash
python -m scripts.train_vit --epochs 10 --batch-size 64 --lr 1e-3 --num-workers 0
python -m scripts.train_distillation --epochs 10 --batch-size 64 --lr 1e-3 --alpha 0.5 --temperature 4.0 --num-workers 0
python -m scripts.analyze_errors
python -m scripts.benchmark_vit
```

В основной части обучается голова ViT-Tiny. В B2 учитель загружается из
`results/model.pt` и остаётся замороженным. Обе версии ученика получают
одинаковые начальные веса.
