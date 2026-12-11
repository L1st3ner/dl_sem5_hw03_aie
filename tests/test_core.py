"""Проверки разделов 1–3 и классификатора на независимых формулах/PyTorch."""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from modules.attention import MultiHeadAttention, scaled_dot_product_attention
from modules.embeddings import (
    LearnablePositionalEmbedding, TokenEmbeddingPipeline, collate_fn,
    sinusoidal_positional_encoding,
)
from modules.text_classifier import TextClassifier, masked_mean_pooling
from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.transformer import TransformerEncoder, TransformerEncoderBlock


@pytest.mark.parametrize("size", [1, 12, 30, 200])
def test_bpe_roundtrip_and_refit(size):
    corpus = ["low lower lowest", "low low new newer", "привет мир", "  мир\tпривет  "]
    tokenizer = BPETokenizer()
    for action in (lambda: tokenizer.encode("low"), lambda: tokenizer.decode([])):
        with pytest.raises(RuntimeError):
            action()
    tokenizer.fit(corpus, size)
    for line in corpus:
        assert tokenizer.decode(tokenizer.encode(line)) == " ".join(line.split())
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
    copied = tokenizer.vocab
    copied.clear()
    assert tokenizer.vocab
    with pytest.raises(KeyError):
        tokenizer.encode("🐱")
    with pytest.raises(KeyError):
        tokenizer.decode([-1])
    tokenizer.fit(["zz zz"], 10)
    assert tokenizer.decode(tokenizer.encode("zz")) == "zz"
    assert "l" not in tokenizer.vocab


def test_bpe_counts_word_frequency_and_stops():
    tokenizer = BPETokenizer()
    tokenizer.fit(["ab ab ab cd"], 5)
    assert tokenizer._merges == [("a", "b</w>")]
    tokenizer.fit(["a b"], 100)
    assert len(tokenizer.vocab) == 2
    with pytest.raises(ValueError):
        tokenizer.fit(["abc"], 0)


def test_smiles_tokens_vocab_specials_and_unknown():
    tokenizer = SmilesTokenizer()
    smiles = ["CC(=O)[O-]", "ClCBr", "C[C@@H](O)[nH]1cccc1", "C/C=C\\C", "C%12CCCCC%12"]
    assert tokenizer.tokenize("ClCBr[nH]") == ["Cl", "C", "Br", "[nH]"]
    with pytest.raises(RuntimeError):
        tokenizer.encode("CC")
    with pytest.raises(RuntimeError):
        tokenizer.decode([])
    tokenizer.fit(smiles)
    assert list(tokenizer.vocab)[:4] == tokenizer.SPECIAL_TOKENS
    assert list(tokenizer.vocab)[4:] == sorted(list(tokenizer.vocab)[4:])
    for text in smiles:
        ids = tokenizer.encode(text)
        assert (ids[0], ids[-1]) == (2, 3)
        assert tokenizer.decode(ids) == text
        assert tokenizer.decode(tokenizer.encode(text, add_special=False)) == text
    assert tokenizer.encode("Z", add_special=False) == [1]
    assert tokenizer.decode([0, 1, 2, 3, 999]) == ""
    assert tokenizer.decode([2, 3], skip_special=False) == "<bos><eos>"
    copy = tokenizer.vocab
    copy.clear()
    assert tokenizer.vocab_size == len(tokenizer.vocab) > 4
    tokenizer.fit([])
    assert tokenizer.vocab_size == 4


@pytest.mark.parametrize("dim", [1, 2, 5, 16])
def test_sinusoidal_encoding_against_scalar_formula(dim):
    actual = sinusoidal_positional_encoding(7, dim)
    expected = torch.tensor([
        [(math.sin if i % 2 == 0 else math.cos)(p / 10000 ** (2 * (i // 2) / dim))
         for i in range(dim)] for p in range(7)
    ])
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("shape", [(0, 4), (5, 0), (-1, 5)])
def test_invalid_positional_sizes(shape):
    with pytest.raises(ValueError):
        sinusoidal_positional_encoding(*shape)
    with pytest.raises(ValueError):
        LearnablePositionalEmbedding(*shape)


def test_learnable_positions_and_padding_mask():
    module = LearnablePositionalEmbedding(5, 3)
    x = torch.zeros(2, 4, 3)
    output = module(x)
    torch.testing.assert_close(output[0], output[1])
    output.sum().backward()
    assert next(module.parameters()).grad is not None
    with pytest.raises(ValueError):
        module(torch.zeros(2, 6, 3))
    ids, mask = collate_fn([[7, 0], [], [3]], pad_id=9)
    assert ids.tolist() == [[7, 0], [9, 9], [3, 9]]
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    assert collate_fn([[], []])[0].shape == (2, 0)
    with pytest.raises(ValueError):
        collate_fn([])


@pytest.mark.parametrize("pos_encoding", ["sinusoidal", "learnable"])
@pytest.mark.parametrize("layer_norm", [True, False])
def test_embedding_pipeline_order_gradients_and_limits(pos_encoding, layer_norm):
    model = TokenEmbeddingPipeline(20, 6, 8, pos_encoding, dropout=0, layer_norm=layer_norm)
    ids = torch.tensor([[2, 3, 0]])
    embeddings = next(m for m in model.modules() if isinstance(m, nn.Embedding))
    expected = embeddings(ids) * math.sqrt(6)
    if pos_encoding == "sinusoidal":
        expected = expected + sinusoidal_positional_encoding(8, 6)[:3]
        assert not any(name.endswith("pe") for name in model.state_dict())
    else:
        expected = next(m for m in model.modules() if isinstance(m, LearnablePositionalEmbedding))(expected)
    if layer_norm:
        expected = next(m for m in model.modules() if isinstance(m, nn.LayerNorm))(expected)
    output = model(ids)
    torch.testing.assert_close(output, expected)
    (output * torch.randn_like(output)).sum().backward()
    assert embeddings.weight.grad[2].abs().sum() > 0
    assert embeddings.weight.grad[0].abs().sum() == 0
    with pytest.raises(ValueError):
        model(torch.ones(1, 9, dtype=torch.long))
    with pytest.raises(ValueError):
        TokenEmbeddingPipeline(20, 6, 8, "invalid")


@pytest.mark.parametrize("leading", [(), (2,), (2, 3), (2, 1, 3)])
def test_attention_matches_pytorch(leading):
    torch.manual_seed(7)
    q = torch.randn(*leading, 3, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(*leading, 5, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn(*leading, 5, 6, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, False, True, True, False]).reshape(*(1,) * len(leading), 1, 5)
    actual, weights = scaled_dot_product_attention(q, k, v, mask)
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
    assert torch.count_nonzero(weights[..., [1, 4]]) == 0
    actual.square().sum().backward()
    for x in (q, k, v):
        assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("heads", [1, 2, 4])
def test_mha_cross_attention_matches_pytorch(heads):
    torch.manual_seed(11)
    model = MultiHeadAttention(8, heads).double()
    reference = nn.MultiheadAttention(8, heads, dropout=0, batch_first=True).double()
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([model.w_q.weight, model.w_k.weight, model.w_v.weight]))
        reference.in_proj_bias.copy_(torch.cat([model.w_q.bias, model.w_k.bias, model.w_v.bias]))
        reference.out_proj.load_state_dict(model.w_o.state_dict())
    q, k, v = torch.randn(2, 3, 8).double(), torch.randn(2, 5, 8).double(), torch.randn(2, 5, 8).double()
    mask = torch.tensor([[True, True, False, False, True], [True, False, True, True, True]])
    actual = model(q, k, v, mask.unsqueeze(1))
    expected, _ = reference(q, k, v, key_padding_mask=~mask)
    torch.testing.assert_close(actual, expected)
    assert sum(p.numel() for p in model.parameters()) == 4 * 8 * 8 + 4 * 8
    with pytest.raises(ValueError):
        MultiHeadAttention(7, 2)


def test_encoder_block_matches_pytorch_and_residual():
    model = TransformerEncoderBlock(8, 2, 16, dropout=0).double()
    ref = nn.TransformerEncoderLayer(8, 2, 16, dropout=0, activation="gelu", batch_first=True, norm_first=True).double()
    with torch.no_grad():
        for name in ("norm1", "norm2", "linear1", "linear2"):
            getattr(ref, name).load_state_dict(getattr(model, name).state_dict())
        ref.self_attn.in_proj_weight.copy_(torch.cat([model.self_attn.w_q.weight, model.self_attn.w_k.weight, model.self_attn.w_v.weight]))
        ref.self_attn.in_proj_bias.copy_(torch.cat([model.self_attn.w_q.bias, model.self_attn.w_k.bias, model.self_attn.w_v.bias]))
        ref.self_attn.out_proj.load_state_dict(model.self_attn.w_o.state_dict())
    x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False], [True, True, True, True, False]])
    actual = model(x, mask.unsqueeze(1))
    torch.testing.assert_close(actual, ref(x, src_key_padding_mask=~mask))
    actual.square().sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert len([m for m in model.modules() if isinstance(m, nn.Dropout)]) == 3
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.weight.zero_()
                m.bias.zero_()
    torch.testing.assert_close(model(x, mask.unsqueeze(1)), x)


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_scratch_classifier_real_encoder_padding_and_gradients(pooling):
    model = TextClassifier(50, 18, d_model=16, num_heads=4, d_ff=32, num_layers=2,
                           max_len=10, dropout=0, pad_idx=7, pooling=pooling)
    model.eval()
    ids = torch.tensor([[2, 8, 3]])
    padded = torch.tensor([[2, 8, 3, 7, 7]])
    torch.testing.assert_close(model(ids), model(padded))
    assert isinstance(model.encoder, TransformerEncoder)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in model.encoder.parameters()) + 16 * 18 + 18
    model(ids).square().sum().backward()
    embedding = next(m for m in model.encoder.modules() if isinstance(m, nn.Embedding))
    assert embedding.weight.grad[8].abs().sum() > 0
    assert embedding.weight.grad[7].abs().sum() == 0
    with pytest.raises(ValueError):
        TextClassifier(10, 2, pooling="invalid")


def test_mean_pooling_empty_rows_and_gradient():
    hidden = torch.tensor([[[1.], [3.], [100.]], [[8.], [9.], [10.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    output = masked_mean_pooling(hidden, mask)
    torch.testing.assert_close(output, torch.tensor([[2.], [0.]]))
    output.sum().backward()
    torch.testing.assert_close(hidden.grad[:, :, 0], torch.tensor([[.5, .5, 0.], [0., 0., 0.]]))


@pytest.mark.parametrize("hidden_shape,mask_shape", [((2, 3), (2, 3)), ((2, 3, 4), (2, 3, 1)), ((2, 3, 4), (2, 4)), ((2, 3, 4), (1, 3))])
def test_mean_pooling_shape_validation(hidden_shape, mask_shape):
    with pytest.raises(ValueError):
        masked_mean_pooling(torch.zeros(hidden_shape), torch.ones(mask_shape, dtype=torch.bool))
