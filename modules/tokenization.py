"""Текстовый BPE-токенизатор и токенизатор SMILES."""

from __future__ import annotations

import re
from collections import Counter
from typing import ClassVar


class BPETokenizer:
    """BPE-токенизатор с маркером конца слова."""

    END_OF_WORD = "</w>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._merges: list[tuple[str, str]] = []
        self._idx_to_token: dict[int, str] = {}
        self._fitted = False


    def fit(self, corpus: list[str], vocab_size: int) -> None:
        """Обучает BPE-токенизатор на корпусе текстов."""
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")

        word_freqs = self._build_word_freqs(corpus)
        splits = self._init_splits(word_freqs)
        vocab = self._base_vocab(splits)
        merges = []

        while len(vocab) < vocab_size:
            frequencies = self._compute_pair_freqs(splits, word_freqs)
            if not frequencies:
                break
            pair = max(frequencies, key=frequencies.__getitem__)
            splits = self._merge_pair(pair, splits)
            merges.append(pair)
            vocab.setdefault("".join(pair), len(vocab))

        self._vocab = vocab
        self._merges = merges
        self._idx_to_token = {index: token for token, index in vocab.items()}
        self._fitted = True

    def encode(self, text: str) -> list[int]:
        """Кодирует текст, применяя слияния в порядке обучения."""
        self._check_fitted()
        return [
            self._vocab[token]
            for word in text.split()
            for token in self._tokenize_word(word)
        ]

    def decode(self, token_ids: list[int]) -> str:
        """Восстанавливает пробелы по маркерам конца слова."""
        self._check_fitted()
        words = []
        parts = []
        for token_id in token_ids:
            token = self._idx_to_token[token_id]
            parts.append(token.removesuffix(self.END_OF_WORD))
            if token.endswith(self.END_OF_WORD):
                words.append("".join(parts))
                parts.clear()
        if parts:
            words.append("".join(parts))
        return " ".join(words)

    @property
    def vocab(self) -> dict[str, int]:
        """Возвращает копию текущего словаря ``{токен: id}``."""
        return self._vocab.copy()


    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если токенизатор не обучен."""
        if not self._fitted:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")

    @staticmethod
    def _build_word_freqs(corpus: list[str]) -> dict[str, int]:
        """Подсчитывает частоты слов в корпусе."""
        freq: Counter[str] = Counter()
        for line in corpus:
            for word in line.strip().split():
                freq[word] += 1
        return dict(freq)

    def _init_splits(
        self, word_freqs: dict[str, int]
    ) -> dict[str, list[str]]:
        """Инициализирует разбиение каждого слова на символы + маркер конца."""
        splits: dict[str, list[str]] = {}
        for word in word_freqs:
            chars = list(word)
            chars[-1] = chars[-1] + self.END_OF_WORD
            splits[word] = chars
        return splits

    @staticmethod
    def _base_vocab(splits: dict[str, list[str]]) -> dict[str, int]:
        """Собирает начальный словарь из всех уникальных символьных токенов."""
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
        """Считает частоты пар с учётом частот слов."""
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
        """Применяет слияние *pair* ко всем разбиениям."""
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
        """Токенизирует одно слово, применяя сохранённые слияния по порядку."""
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


class SmilesTokenizer:
    """Токенизирует SMILES с сохранением атомов в скобках, Br и Cl."""

    SPECIAL_TOKENS: ClassVar[list[str]] = ["<pad>", "<unk>", "<bos>", "<eos>"]

    # Regex для токенизации SMILES. Порядок альтернатив гарантирует приоритет.
    _SMILES_REGEX = re.compile(
        r"(\[[^\]]+\]|Br|Cl|[A-Za-z0-9@#%=\\/\+\-\.\(\)])"
    )

    def __init__(self) -> None:
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}


    def tokenize(self, smiles: str) -> list[str]:
        return self._SMILES_REGEX.findall(smiles)

    def fit(self, smiles_list: list[str]) -> None:
        """Строит словарь по корпусу SMILES-строк."""
        tokens = {token for smiles in smiles_list for token in self.tokenize(smiles)}
        ordered_tokens = self.SPECIAL_TOKENS + sorted(tokens.difference(self.SPECIAL_TOKENS))
        self._idx_to_token = dict(enumerate(ordered_tokens))
        self._token_to_idx = {token: index for index, token in self._idx_to_token.items()}

    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        """Кодирует SMILES, заменяя незнакомые токены на <unk>."""
        self._check_fitted()
        unknown = self._token_to_idx["<unk>"]
        ids = [self._token_to_idx.get(token, unknown) for token in self.tokenize(smiles)]
        if add_special:
            return [self._token_to_idx["<bos>"], *ids, self._token_to_idx["<eos>"]]
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        """Склеивает токены SMILES и пропускает неизвестные ID."""
        self._check_fitted()
        tokens = (self._idx_to_token[token_id] for token_id in token_ids if token_id in self._idx_to_token)
        if skip_special:
            tokens = (token for token in tokens if token not in self.SPECIAL_TOKENS)
        return "".join(tokens)

    @property
    def vocab(self) -> dict[str, int]:
        """Возвращает копию словаря ``{токен: id}``."""
        return self._token_to_idx.copy()

    @property
    def vocab_size(self) -> int:
        """Возвращает размер словаря (включая специальные токены)."""
        return len(self._token_to_idx)


    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если словарь не построен."""
        if not self._token_to_idx:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")
