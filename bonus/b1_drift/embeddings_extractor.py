"""Совместимый путь импорта для ``extract_embeddings``.

Шаблон хранит реализацию в ``embedding_extractor.py``, а пакет и текст
задания импортируют ``embeddings_extractor``.
"""

from .embedding_extractor import extract_embeddings

__all__ = ["extract_embeddings"]