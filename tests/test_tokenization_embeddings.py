import pytest
import torch

from modules.embeddings import (
    LearnablePositionalEmbedding,
    TokenEmbeddingPipeline,
    collate_fn,
    sinusoidal_positional_encoding,
)
from modules.tokenization import BPETokenizer, SmilesTokenizer


def test_bpe_requires_fit_and_normalizes_whitespace():
    tokenizer = BPETokenizer()
    with pytest.raises(RuntimeError):
        tokenizer.encode("a")
    with pytest.raises(RuntimeError):
        tokenizer.decode([])

    tokenizer.fit(["  aba   ab  "], vocab_size=10)
    ids = tokenizer.encode("  aba\n ab ")
    assert tokenizer.decode(ids) == "aba ab"
    vocab = tokenizer.vocab
    vocab["corruption"] = 100
    assert "corruption" not in tokenizer.vocab


def test_bpe_rejects_oov_symbols_and_unknown_ids_and_invalid_vocab_size():
    tokenizer = BPETokenizer()
    with pytest.raises(ValueError):
        tokenizer.fit(["abc"], vocab_size=0)
    tokenizer.fit(["abc"], vocab_size=20)
    with pytest.raises(KeyError):
        tokenizer.encode("z")
    with pytest.raises(KeyError):
        tokenizer.decode([10_000])


def test_smiles_priority_and_vocabulary_ids_and_unknown_tokens():
    tokenizer = SmilesTokenizer()
    assert tokenizer.tokenize("BrCl[C@@H](O)[nH]") == [
        "Br", "Cl", "[C@@H]", "(", "O", ")", "[nH]"
    ]
    with pytest.raises(RuntimeError):
        tokenizer.encode("C")
    tokenizer.fit(["ClC(=O)[O-]", "Br"])
    vocab = tokenizer.vocab
    assert [vocab[token] for token in tokenizer.SPECIAL_TOKENS] == [0, 1, 2, 3]
    assert list(vocab)[4:] == sorted(list(vocab)[4:])
    assert tokenizer.encode("Q", add_special=False) == [vocab["<unk>"]]
    encoded = tokenizer.encode("ClC(=O)[O-]")
    assert encoded[0] == vocab["<bos>"] and encoded[-1] == vocab["<eos>"]
    assert tokenizer.decode(encoded) == "ClC(=O)[O-]"
    assert tokenizer.decode([9999]) == ""
    assert tokenizer.vocab_size == len(vocab)
    vocab["new"] = 99
    assert "new" not in tokenizer.vocab


@pytest.mark.parametrize("max_len,d_model", [(0, 2), (2, 0), (-1, 2), (2, -1)])
def test_positional_encodings_reject_invalid_sizes(max_len, d_model):
    with pytest.raises(ValueError):
        sinusoidal_positional_encoding(max_len, d_model)
    with pytest.raises(ValueError):
        LearnablePositionalEmbedding(max_len, d_model)


def test_sinusoidal_encoding_handles_odd_dimension_and_matches_formula():
    actual = sinusoidal_positional_encoding(3, 5)
    positions = torch.arange(3, dtype=torch.float32).unsqueeze(1)
    scales = torch.pow(10000.0, -torch.arange(0, 5, 2, dtype=torch.float32) / 5)
    angles = positions * scales
    expected = torch.empty(3, 5)
    expected[:, 0::2] = torch.sin(angles)
    expected[:, 1::2] = torch.cos(angles[:, :2])
    assert actual.shape == (3, 5)
    torch.testing.assert_close(actual, expected)


def test_learnable_positions_add_to_input_and_reject_long_sequences():
    positional = LearnablePositionalEmbedding(max_len=3, d_model=2)
    with torch.no_grad():
        next(positional.parameters()).copy_(torch.arange(6).reshape(3, 2))
    x = torch.ones(2, 2, 2)
    torch.testing.assert_close(positional(x), x + torch.tensor([[[0.0, 1.0], [2.0, 3.0]]]))
    with pytest.raises(ValueError):
        positional(torch.ones(1, 4, 2))


def test_collate_pads_with_mask_and_supports_empty_sequences():
    ids, mask = collate_fn([[4, 5], [], [6]], pad_id=9)
    assert ids.dtype == torch.long
    assert mask.dtype == torch.bool
    assert ids.tolist() == [[4, 5], [9, 9], [6, 9]]
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    with pytest.raises(ValueError):
        collate_fn([])


def test_pipeline_sinusoidal_buffer_is_nonpersistent_and_matches_operation_order():
    pipeline = TokenEmbeddingPipeline(
        vocab_size=4, d_model=3, max_len=3, dropout=0, layer_norm=False, pad_idx=0
    )
    assert "positional_encoding" not in pipeline.state_dict()
    assert not pipeline.positional_encoding.requires_grad
    assert torch.count_nonzero(pipeline.embedding.weight[0]) == 0
    with torch.no_grad():
        pipeline.embedding.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(4, 3))
    ids = torch.tensor([[1, 0]])
    expected = pipeline.embedding(ids) * (3**0.5) + pipeline.positional_encoding[:2]
    torch.testing.assert_close(pipeline(ids), expected)


def test_pipeline_learnable_layer_norm_dropout_and_length_validation():
    pipeline = TokenEmbeddingPipeline(
        vocab_size=5, d_model=4, max_len=2, pos_encoding="learnable", dropout=0,
        layer_norm=True,
    )
    out = pipeline(torch.tensor([[1, 2]]))
    assert out.shape == (1, 2, 4)
    torch.testing.assert_close(out.mean(-1), torch.zeros(1, 2), atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        pipeline(torch.tensor([[1, 2, 3]]))
    with pytest.raises(ValueError):
        TokenEmbeddingPipeline(4, 2, 3, pos_encoding="rotary")

    all_dropout = TokenEmbeddingPipeline(4, 2, 2, dropout=1, layer_norm=False)
    all_dropout.train()
    assert torch.equal(all_dropout(torch.tensor([[1]])), torch.zeros(1, 1, 2))
