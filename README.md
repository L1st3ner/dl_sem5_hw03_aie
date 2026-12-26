# HW3, CV variant

Implementation of the required Transformer/ViT components and the B4 multi-task learning bonus.

- `dl_sem5_hw03_aie.ipynb` — course notebook.
- `modules/` — tokenization, embeddings, attention, Transformer encoder, and ViT patch embedding.
- `bonus/b4_multitask/` — multi-task classification/regression implementation.
- `scripts/` — training entry points.
- `results/` — trained checkpoints, metrics, and plots.
- `tests/` — implementation checks.

Student ID and selected bonus are recorded in `student.json`. Main ViT training metrics and B4 test metrics are in the corresponding `results/` directories.

Install dependencies from `requirements-cpu.txt` or `requirements-gpu.txt`. The main training entry point is `python -m scripts.train_vit`; the B4 entry point is `python -m scripts.train_multitask`.
