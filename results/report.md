# Результаты ДЗ 3

ИСУ: 465809. Выбранный бонус: B2 (knowledge distillation).

## Реализация

Разделы 1–2: BPE и SMILES-токенизация, позиционные кодировки, сборка батчей,
embedding pipeline, scaled dot-product attention и multi-head attention.

Раздел 3: pre-norm TransformerEncoderBlock с residual connections и FFN
Linear → GELU → Dropout → Linear → Dropout; полный encoder из embedding pipeline,
стека блоков и финального LayerNorm. Маска исключает padding из ключей attention.

Раздел 4: PatchEmbedding через Conv2d с kernel_size=stride=patch_size. Ручной
компонент проверяется отдельно; реальное обучение использует предобученную
vit_tiny_patch16_224 из timm с замороженным backbone и новой головой на 10 классов.

B2: student с тремя блоками, pretrained=False. Loss состоит из alpha*T²*KL
и (1-alpha)*CrossEntropy. KL вычисляется через log-probabilities student и
probabilities teacher. Teacher заморожен, его forward выполняется без градиентов.
Baseline и distillation начинают с одинаковых случайных весов, используют один
seed, AdamW, cosine scheduler, аугментации, batch size и число эпох.

## Обучение и результаты

Все модели обучены на RTX 5070. EuroSAT: train 16 200, validation 5 400,
test 5 400. Seed 42, batch size 64, learning rate 0.001, 10 эпох.
Для B2: alpha=0.5, temperature=4.0. Test используется только для финальной оценки.

| Модель | Параметры | Test accuracy | Test CE loss | Обучение, с |
|---|---:|---:|---:|---:|
| Teacher, ViT-Tiny, 12 блоков | 5,526,346 | 93.56% | 0.1943 | 408.7 |
| Student, 3 блока, distillation | 1,522,570 | 90.63% | 0.2963 | 430.4 |
| Student, 3 блока, baseline | 1,522,570 | 90.39% | 0.2803 | 396.9 |

Teacher обучает только 1 930 параметров головы. Student содержит в
3.63 раза меньше параметров, сокращение составляет
72.45%. В данном запуске разница test accuracy
между distillation и baseline составляет +0.24
процентного пункта. Это результат одного seed и фиксированного бюджета обучения,
а не оценка статистической значимости или универсального преимущества метода.

## Матрица ошибок основной модели

Наиболее частая путаница — River и Highway: 30 рек классифицированы как дороги,
23 дороги — как реки. Вероятное объяснение: узкие протяжённые структуры сходной
геометрии на небольших спутниковых снимках.

PermanentCrop и HerbaceousVegetation также смешиваются: 17 и 9 ошибок в
соответствующих направлениях. Возможно, это связано с похожими цветом и текстурой
растительного покрова, особенно при отсутствии явных границ полей.

## Запуск

Из корня репозитория в окружении с CUDA:

```powershell
.\.venv\Scripts\python.exe -m scripts.train_vit --epochs 10 --batch-size 64 --lr 1e-3 --num-workers 2 --device cuda
.\.venv\Scripts\python.exe -m scripts.train_distillation --epochs 10 --batch-size 64 --lr 1e-3 --alpha 0.5 --temperature 4.0 --num-workers 2
```

Фактические версии Python, CUDA и библиотек сохранены в environment.json.
Локально пройдена 31 проверка: численное сравнение с PyTorch, маски, padding,
градиенты, остаточные связи, проекция патчей, loss дистилляции, архитектура student,
циклы обучения, CPU и CUDA. Закрытые автотесты преподавателя запускаются отдельно в CI.

Все восемь обязательных артефактов созданы реальными запусками; оба state_dict
проверены строгой загрузкой в соответствующие архитектуры.
