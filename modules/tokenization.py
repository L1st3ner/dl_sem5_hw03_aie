from __future__ import annotations

import re
from collections import Counter
from typing import ClassVar


class BPETokenizer:
    END_OF_WORD = "</w>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._merges: list[tuple[str, str]] = []

    def fit(self, corpus: list[str], vocab_size: int) -> None:
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")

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
        self._check_fitted()
        result = []

        for word in text.split():
            base_tokens = list(word)
            base_tokens[-1] += self.END_OF_WORD

            for token in base_tokens:
                if token not in self._vocab:
                    raise KeyError(token)

            result.extend(self._vocab[token] for token in self._tokenize_word(word))

        return result

    def decode(self, token_ids: list[int]) -> str:
        self._check_fitted()
        reverse_vocab = {index: token for token, index in self._vocab.items()}
        text = "".join(reverse_vocab[index] for index in token_ids)

        return " ".join(text.replace(self.END_OF_WORD, " ").split())

    @property
    def vocab(self) -> dict[str, int]:
        return self._vocab.copy()

    def _check_fitted(self) -> None:
        if not self._vocab:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")

    @staticmethod
    def _build_word_freqs(corpus: list[str]) -> dict[str, int]:
        freq: Counter[str] = Counter()
        for line in corpus:
            for word in line.strip().split():
                freq[word] += 1
        return dict(freq)

    def _init_splits(self, word_freqs: dict[str, int]) -> dict[str, list[str]]:
        splits: dict[str, list[str]] = {}
        for word in word_freqs:
            chars = list(word)
            chars[-1] = chars[-1] + self.END_OF_WORD
            splits[word] = chars
        return splits

    @staticmethod
    def _base_vocab(splits: dict[str, list[str]]) -> dict[str, int]:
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
        pair_freqs: Counter[tuple[str, str]] = Counter()
        for word, parts in splits.items():
            freq = word_freqs[word]
            for i in range(len(parts) - 1):
                pair_freqs[parts[i], parts[i + 1]] += freq
        return dict(pair_freqs)

    @staticmethod
    def _merge_pair(pair: tuple[str, str], splits: dict[str, list[str]]) -> dict[str, list[str]]:
        a, b = pair
        merged = a + b
        new_splits: dict[str, list[str]] = {}
        for word, parts in splits.items():
            new_parts: list[str] = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == a and (parts[i + 1] == b):
                    new_parts.append(merged)
                    i += 2
                else:
                    new_parts.append(parts[i])
                    i += 1
            new_splits[word] = new_parts
        return new_splits

    def _tokenize_word(self, word: str) -> list[str]:
        chars = list(word)
        chars[-1] = chars[-1] + self.END_OF_WORD
        for a, b in self._merges:
            merged = a + b
            new_chars: list[str] = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and chars[i] == a and (chars[i + 1] == b):
                    new_chars.append(merged)
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars
        return chars


class SmilesTokenizer:
    SPECIAL_TOKENS: ClassVar[list[str]] = ["<pad>", "<unk>", "<bos>", "<eos>"]
    _SMILES_REGEX = re.compile("(\\[[^\\]]+\\]|Br|Cl|[A-Za-z0-9@#%=\\\\/\\+\\-\\.\\(\\)])")

    def __init__(self) -> None:
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}

    def tokenize(self, smiles: str) -> list[str]:
        return self._SMILES_REGEX.findall(smiles)

    def fit(self, smiles_list: list[str]) -> None:
        tokens = {token for smiles in smiles_list for token in self.tokenize(smiles)}
        vocabulary = self.SPECIAL_TOKENS + sorted(tokens - set(self.SPECIAL_TOKENS))
        self._token_to_idx = {token: index for index, token in enumerate(vocabulary)}
        self._idx_to_token = {index: token for token, index in self._token_to_idx.items()}

    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        self._check_fitted()
        unknown_id = self._token_to_idx["<unk>"]
        ids = [self._token_to_idx.get(token, unknown_id) for token in self.tokenize(smiles)]

        if add_special:
            ids = [self._token_to_idx["<bos>"], *ids, self._token_to_idx["<eos>"]]

        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        self._check_fitted()
        tokens = [self._idx_to_token[index] for index in token_ids if index in self._idx_to_token]

        if skip_special:
            tokens = [token for token in tokens if token not in self.SPECIAL_TOKENS]

        return "".join(tokens)

    @property
    def vocab(self) -> dict[str, int]:
        return self._token_to_idx.copy()

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_idx)

    def _check_fitted(self) -> None:
        if not self._token_to_idx:
            raise RuntimeError("Tokenizer is not fitted. Call fit() first.")
