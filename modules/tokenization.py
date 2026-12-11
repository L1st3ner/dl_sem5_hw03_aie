"""Разделы 1.1–1.2: BPE-токенизатор и regex-токенизатор SMILES."""

from __future__ import annotations

import re
from collections import Counter
from typing import ClassVar
# ======================================================================
# Задание 1.1. Byte Pair Encoding
# ======================================================================

class BPETokenizer:
    """Byte Pair Encoding с маркером конца слова ``</w>``.

    Слияния выбираются по частотам соседних пар с учётом частоты слов.
    Словарь сохраняет исходные символы и все добавленные слитые токены.
    """

    END_OF_WORD = "</w>"
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._merges: list[tuple[str, str]] = []

    # ------------------------------------------------------------------
    # Публичный интерфейс
    # ------------------------------------------------------------------

    def fit(self, corpus: list[str], vocab_size: int) -> None:
        """Обучает словарь до ``vocab_size`` либо до исчерпания пар.

        Повторный вызов заменяет словарь и список слияний.
        При ``vocab_size < 1`` возникает ``ValueError``.
        """
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        word_freqs = self._build_word_freqs(corpus)
        splits = self._init_splits(word_freqs)
        self._vocab = self._base_vocab(splits)
        self._merges = []
        while len(self._vocab) < vocab_size:
            pair_freqs = self._compute_pair_freqs(splits, word_freqs)
            if not pair_freqs:
                break
            pair = max(pair_freqs, key=pair_freqs.get)
            splits = self._merge_pair(pair, splits)
            self._merges.append(pair)
            merged = "".join(pair)
            if merged not in self._vocab:
                self._vocab[merged] = len(self._vocab)
    def encode(self, text: str) -> list[int]:
        """Кодирует слова, применяя сохранённые слияния в порядке обучения.

        До обучения возникает ``RuntimeError``, для неизвестного токена — ``KeyError``.
        """
        self._check_fitted()
        return [
            self._vocab[token]
            for word in text.split()
            for token in self._tokenize_word(word)
        ]

    def decode(self, token_ids: list[int]) -> str:
        """Восстанавливает слова по id и маркерам ``</w>``.

        Пробелы нормализуются. Неизвестный id вызывает ``KeyError``,
        вызов до обучения — ``RuntimeError``.
        """
        self._check_fitted()
        idx_to_token = {idx: token for token, idx in self._vocab.items()}
        text = "".join(idx_to_token[idx] for idx in token_ids)
        return " ".join(text.replace(self.END_OF_WORD, " ").split())

    @property
    def vocab(self) -> dict[str, int]:
        """Возвращает копию текущего словаря ``{токен: id}``."""
        return self._vocab.copy()

    # ------------------------------------------------------------------
    # Вспомогательные операции BPE
    # ------------------------------------------------------------------
    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если токенизатор не обучен."""
        if not self._vocab:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")

    @staticmethod
    def _build_word_freqs(corpus: list[str]) -> dict[str, int]:
        """Подсчитывает частоты слов в корпусе.
        Returns:
            Словарь ``{слово: частота}``.
        """
        freq: Counter[str] = Counter()
        for line in corpus:
            for word in line.strip().split():
                freq[word] += 1
        return dict(freq)

    def _init_splits(
        self, word_freqs: dict[str, int]
    ) -> dict[str, list[str]]:
        """Разбивает слова на символы, добавляя ``</w>`` к последнему символу."""
        splits: dict[str, list[str]] = {}
        for word in word_freqs:
            chars = list(word)
            chars[-1] = chars[-1] + self.END_OF_WORD
            splits[word] = chars
        return splits

    @staticmethod
    def _base_vocab(splits: dict[str, list[str]]) -> dict[str, int]:
        """Назначает id исходным токенам в порядке первого появления."""
        vocab: dict[str, int] = {}
        for parts in splits.values():
            for part in parts:
                if part not in vocab:
                    vocab[part] = len(vocab)
        return vocab

    @staticmethod
    def _compute_pair_freqs(
        splits: dict[str, list[str]], word_freqs: dict[str, int]
    ) -> dict[tuple[str, str], int]:
        """Считает частоты соседних пар с учётом частоты каждого слова."""
        pair_freqs: Counter[tuple[str, str]] = Counter()
        for word, parts in splits.items():
            freq = word_freqs[word]
            for i in range(len(parts) - 1):
                pair_freqs[(parts[i], parts[i + 1])] += freq
        return dict(pair_freqs)
    @staticmethod
    def _merge_pair(
        pair: tuple[str, str], splits: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        """Возвращает разбиения со слитыми непересекающимися вхождениями пары."""
        a, b = pair
        merged = a + b
        new_splits: dict[str, list[str]] = {}
        for word, parts in splits.items():
            new_parts: list[str] = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and parts[i + 1] == b:
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            new_splits[word] = new_parts
        return new_splits
    def _tokenize_word(self, word: str) -> list[str]:
        """Применяет к символьному разбиению слова все обученные слияния."""
        chars = list(word)
        chars[-1] = chars[-1] + self.END_OF_WORD
        for a, b in self._merges:
            merged = a + b
            new_chars: list[str] = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and chars[i] == a and chars[i + 1] == b:
                    new_chars.append(merged)
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars
        return chars
# ======================================================================
# Задание 1.2. SMILES-токенизатор
# ======================================================================

class SmilesTokenizer:
    """Токенизация SMILES с сохранением атомов в скобках, ``Br`` и ``Cl``.

    Id 0–3 соответствуют ``<pad>``, ``<unk>``, ``<bos>``, ``<eos>``;
    остальные токены упорядочены лексикографически.
    """

    SPECIAL_TOKENS: ClassVar[list[str]] = ["<pad>", "<unk>", "<bos>", "<eos>"]
    # Regex для токенизации SMILES. Порядок альтернатив гарантирует приоритет.
    _SMILES_REGEX = re.compile(
        r"(\[[^\]]+\]|Br|Cl|[A-Za-z0-9@#%=\\/\+\-\.\(\)])"
    )

    def __init__(self) -> None:
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Публичный интерфейс
    # ------------------------------------------------------------------
    def tokenize(self, smiles: str) -> list[str]:
        """Выделяет атомы в скобках, ``Br``/``Cl`` и одиночные символы SMILES."""
        return self._SMILES_REGEX.findall(smiles)
    def fit(self, smiles_list: list[str]) -> None:
        """Строит прямой и обратный словари со специальными id 0–3."""
        tokens = sorted({token for smiles in smiles_list for token in self.tokenize(smiles)})
        self._token_to_idx = {
            token: idx for idx, token in enumerate(self.SPECIAL_TOKENS + tokens)
        }
        self._idx_to_token = {idx: token for token, idx in self._token_to_idx.items()}
    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        """Кодирует SMILES; неизвестные токены заменяются на ``<unk>``.

        При ``add_special=True`` добавляются ``<bos>`` и ``<eos>``.
        До построения словаря возникает ``RuntimeError``.
        """
        self._check_fitted()
        ids = [self._token_to_idx.get(token, self._token_to_idx["<unk>"])
               for token in self.tokenize(smiles)]
        if add_special:
            ids = [self._token_to_idx["<bos>"], *ids, self._token_to_idx["<eos>"]]
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        """Конкатенирует токены без разделителей; неизвестные id пропускаются.

        При ``skip_special=True`` удаляются все четыре специальных токена.
        До построения словаря возникает ``RuntimeError``.
        """
        self._check_fitted()
        tokens = [self._idx_to_token[idx] for idx in token_ids if idx in self._idx_to_token]
        if skip_special:
            tokens = [token for token in tokens if token not in self.SPECIAL_TOKENS]
        return "".join(tokens)

    @property
    def vocab(self) -> dict[str, int]:
        """Возвращает копию словаря ``{токен: id}``."""
        return self._token_to_idx.copy()

    @property
    def vocab_size(self) -> int:
        """Возвращает размер словаря (включая специальные токены)."""
        return len(self._token_to_idx)
    # ------------------------------------------------------------------
    # Вспомогательные операции
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если словарь не построен."""
        if not self._token_to_idx:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")
