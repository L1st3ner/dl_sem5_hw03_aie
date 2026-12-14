import pytest
import torch
import torch.nn.functional as F

from bonus.b1_drift import (
    DriftDetector, cosine_centroid_distance, extract_embeddings,
    mmd_rbf, sliced_wasserstein_distance,
)
from modules.attention import MultiHeadAttention, scaled_dot_product_attention
from modules.embeddings import TokenEmbeddingPipeline, collate_fn, sinusoidal_positional_encoding
from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.transformer import TransformerEncoder
from modules.vit import PatchEmbedding


def test_bpe():
    tok = BPETokenizer()
    with pytest.raises(RuntimeError):
        tok.encode("a")
    tok.fit(["мама мыла раму", "мама"], 12)
    assert tok.decode(tok.encode(" мама  мыла раму ")) == "мама мыла раму"
    tok.fit(["aaaa aaaa"], 100)
    assert len(tok.encode("aaaa")) == 1
    with pytest.raises(KeyError):
        tok.encode("мама")


def test_smiles():
    tok = SmilesTokenizer()
    text = "Cl[C@@H](Br)C(=O)[O-]"
    tok.fit([text])
    assert tok.tokenize(text)[:4] == ["Cl", "[C@@H]", "(", "Br"]
    assert tok.decode(tok.encode(text)) == text
    assert tok.encode("F") == [2, 1, 3]


@pytest.mark.parametrize("dim", [1, 5, 8])
def test_positions(dim):
    pe = sinusoidal_positional_encoding(12, dim)
    for i in range(dim):
        angle = torch.arange(12) / 10000 ** (2 * (i // 2) / dim)
        torch.testing.assert_close(pe[:, i], angle.cos() if i % 2 else angle.sin())


@pytest.mark.parametrize("mode", ["learnable", "sinusoidal"])
def test_embedding(mode):
    ids, mask = collate_fn([[1, 2], [], [3]], pad_id=4)
    assert ids.tolist() == [[1, 2], [4, 4], [3, 4]]
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    layer = TokenEmbeddingPipeline(5, 7, 2, mode, pad_idx=4)
    layer(ids).sum().backward()
    assert layer.token_embedding.weight.grad[4].count_nonzero() == 0
    with pytest.raises(ValueError):
        layer(torch.ones(1, 3, dtype=torch.long))


def test_masked_attention():
    q, k, v = torch.randn(3, 2, 3, 5, 4)
    mask = torch.ones(2, 1, 5, 5, dtype=torch.bool).tril()
    mask[0, :, 0] = False
    out, weights = scaled_dot_product_attention(q, k, v, mask)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, mask))
    assert weights.masked_select(~mask).count_nonzero() == 0


def test_cross_attention():
    model = MultiHeadAttention(12, 3)
    ref = torch.nn.MultiheadAttention(12, 3, batch_first=True)
    projections = [model.w_q, model.w_k, model.w_v]
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([p.weight for p in projections]))
        ref.in_proj_bias.copy_(torch.cat([p.bias for p in projections]))
        ref.out_proj.load_state_dict(model.w_o.state_dict())
    q = torch.randn(2, 3, 12)
    k, v = torch.randn(2, 2, 7, 12)
    mask = torch.arange(7) < torch.tensor([[4], [6]])
    expected, _ = ref(q, k, v, key_padding_mask=~mask)
    torch.testing.assert_close(model(q, k, v, mask[:, None]), expected)


def test_encoder_padding():
    model = TransformerEncoder(8, 12, 3, 16, 2, 8)
    ids, mask = collate_fn([[1, 2], [], [1, 2, 3]])
    out = extract_embeddings(model, ids, mask)
    assert model.training and not out.requires_grad
    assert out[1].count_nonzero() == 0
    single = extract_embeddings(model, ids[:1, :2], mask[:1, :2])
    torch.testing.assert_close(out[:1], single)
    model(ids, mask).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_patches():
    layer = PatchEmbedding(3, 4, 8)
    x = torch.randn(2, 3, 12, 16)
    patches = F.unfold(x, 4, stride=4).transpose(1, 2)
    expected = F.linear(patches, layer.proj.weight.flatten(1), layer.proj.bias)
    torch.testing.assert_close(layer(x), expected)
    with pytest.raises(ValueError):
        layer(x[:, :, :-1])


def test_distances():
    x = torch.ones(1, 1)
    y = torch.full((4, 1), -1.)
    assert cosine_centroid_distance(x, y) == 2
    assert mmd_rbf(x, x) == 0
    torch.testing.assert_close(mmd_rbf(x, y, gamma=0.25), 2 - 2 * torch.exp(torch.tensor(-1.)))
    state = torch.get_rng_state()
    assert sliced_wasserstein_distance(x, y, seed=1) == 2
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("metric", ["cosine", "mmd", "swd"])
def test_detector(metric):
    detector = DriftDetector(metric, window_size=4, step=2)
    baseline = torch.ones(8, 1)
    detector.fit(baseline)
    assert detector.detect(baseline[:2])["distances"] == []
    result = detector.detect(torch.cat((baseline, -baseline)))
    assert result["threshold"] == 0
    assert result["drift_index"] == 6
    assert len(result["distances"]) == 7
