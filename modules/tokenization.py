"""Раздел 1a. Токенизация: BPE и SMILES.

Классы:
    BPETokenizer    — Byte Pair Encoding для текста (задание 1.1).
    SmilesTokenizer — regex-based токенизатор для SMILES (задание 1.2).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import ClassVar


# ======================================================================
# Задание 1.1. Byte Pair Encoding
# ======================================================================

class BPETokenizer:
    """Byte Pair Encoding токенизатор.

    Алгоритм BPE итеративно объединяет наиболее частотную пару соседних
    токенов в корпусе, пока размер словаря не достигнет заданного
    ``vocab_size`` или пока не останется частотных пар для слияния.

    При обучении к последнему символу каждого слова добавляется маркер
    конца слова ``END_OF_WORD`` (``</w>``). Это позволяет корректно
    восстанавливать границы слов при декодировании.

    Пример использования::

        tokenizer = BPETokenizer()
        tokenizer.fit(["hello world", "hello there"], vocab_size=20)
        ids = tokenizer.encode("hello world")
        text = tokenizer.decode(ids)

    Атрибуты:
        END_OF_WORD: Маркер конца слова (``"</w>"``).
    """

    END_OF_WORD = "</w>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._merges: list[tuple[str, str]] = []

    # ------------------------------------------------------------------
    # Public API — реализуйте эти методы
    # ------------------------------------------------------------------

    def fit(self, corpus: list[str], vocab_size: int) -> None:
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")

        self._vocab = {}
        self._merges = []

        word_freqs = self._build_word_freqs(corpus)
        if not word_freqs:
            return

        splits = self._init_splits(word_freqs)
        self._vocab = self._base_vocab(splits)

        while len(self._vocab) < vocab_size:
            pair_freqs = self._compute_pair_freqs(splits, word_freqs)
            if not pair_freqs:
                break

            # самая частотная пара; при равенстве - первая по порядку появления
            best_pair = max(pair_freqs, key=lambda p: pair_freqs[p])
            splits = self._merge_pair(best_pair, splits)
            self._merges.append(best_pair)

            merged_token = best_pair[0] + best_pair[1]
            if merged_token not in self._vocab:
                self._vocab[merged_token] = len(self._vocab)

    def encode(self, text: str) -> list[int]:
        self._check_fitted()
        ids: list[int] = []
        for word in text.strip().split():
            for sub in self._tokenize_word(word):
                if sub not in self._vocab:
                    raise KeyError(f"Unknown token: {sub!r}")
                ids.append(self._vocab[sub])
        return ids


    def decode(self, token_ids: list[int]) -> str:
        self._check_fitted()
        inv_vocab = {v: k for k, v in self._vocab.items()}

        words: list[str] = []
        current = ""
        for tid in token_ids:
            if tid not in inv_vocab:
                raise KeyError(f"Unknown token id: {tid}")
            token = inv_vocab[tid]
            if token.endswith(self.END_OF_WORD):
                current += token[: -len(self.END_OF_WORD)]
                words.append(current)
                current = ""
            else:
                current += token
        if current:
            words.append(current)
        return " ".join(words)

    @property
    def vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    # ------------------------------------------------------------------
    # Private helpers — уже реализованы, используйте их в методах выше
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
        """Инициализирует разбиение каждого слова на символы + маркер конца.

        Returns:
            Словарь ``{слово: [символ_1, ..., символ_n + END_OF_WORD]}``.
        """
        splits: dict[str, list[str]] = {}
        for word in word_freqs:
            chars = list(word)
            chars[-1] = chars[-1] + self.END_OF_WORD
            splits[word] = chars
        return splits

    @staticmethod
    def _base_vocab(splits: dict[str, list[str]]) -> dict[str, int]:
        """Собирает начальный словарь из всех уникальных символьных токенов.

        Returns:
            Словарь ``{токен: id}``.
        """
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
        """Считает частоту каждой пары соседних токенов во всех разбиениях.

        Returns:
            Словарь ``{(токен_a, токен_b): суммарная_частота}``.
        """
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
        """Применяет слияние *pair* ко всем разбиениям.

        Returns:
            Новые разбиения с применённым слиянием.
        """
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
        """Токенизирует одно слово, применяя сохранённые слияния по порядку.

        Returns:
            Список подслов.
        """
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
    """Regex-based токенизатор для молекулярных формул в формате SMILES.

    Правила токенизации (в порядке убывания приоритета):
        1. Любая подстрока в квадратных скобках — один токен:
           ``[nH]``, ``[C@@H]``, ``[O-]``.
        2. Двухбуквенные обозначения элементов ``Br``, ``Cl`` — один токен.
        3. Остальные символы (буквы, цифры, скобки, ``=``, ``#``, ``/``,
           ``\\``, ``+``, ``-``, ``.``, ``@``, ``%``) — отдельные токены.

    Словарь строится по корпусу SMILES-строк. Первые четыре идентификатора
    (0–3) зарезервированы за специальными токенами ``SPECIAL_TOKENS``.
    Остальные токены упорядочены лексикографически.

    Атрибуты:
        SPECIAL_TOKENS: Список специальных токенов в порядке их id:
            ``["<pad>", "<unk>", "<bos>", "<eos>"]``.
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
    # Public API — реализуйте эти методы
    # ------------------------------------------------------------------

    def tokenize(self, smiles: str) -> list[str]:
        return self._SMILES_REGEX.findall(smiles)

    def fit(self, smiles_list: list[str]) -> None:
        self._token_to_idx = {}
        self._idx_to_token = {}

        for i, tok in enumerate(self.SPECIAL_TOKENS):
            self._token_to_idx[tok] = i
            self._idx_to_token[i] = tok

        all_tokens: set[str] = set()
        for smiles in smiles_list:
            all_tokens.update(self.tokenize(smiles))

        for tok in sorted(all_tokens):
            if tok in self._token_to_idx:
                continue
            idx = len(self._token_to_idx)
            self._token_to_idx[tok] = idx
            self._idx_to_token[idx] = tok


    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        self._check_fitted()
        unk_id = self._token_to_idx["<unk>"]
        ids = [self._token_to_idx.get(tok, unk_id) for tok in self.tokenize(smiles)]
        if add_special:
            ids = [self._token_to_idx["<bos>"]] + ids + [self._token_to_idx["<eos>"]]
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        self._check_fitted()
        special = set(self.SPECIAL_TOKENS)
        parts: list[str] = []
        for tid in token_ids:
            tok = self._idx_to_token.get(tid)
            if tok is None:
                continue
            if skip_special and tok in special:
                continue
            parts.append(tok)
        return "".join(parts)
    @property
    def vocab(self) -> dict[str, int]:
        return dict(self._token_to_idx)

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_idx)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Бросает ``RuntimeError``, если словарь не построен."""
        if not self._token_to_idx:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")