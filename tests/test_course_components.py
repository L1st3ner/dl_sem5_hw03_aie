import pytest
import torch

from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import (LearnablePositionalEmbedding, TokenEmbeddingPipeline,
                                collate_fn, sinusoidal_positional_encoding)
from modules.attention import MultiHeadAttention, scaled_dot_product_attention
from modules.transformer import TransformerEncoder, TransformerEncoderBlock
from bonus.b1_drift.drift_metrics import mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance
from bonus.b1_drift.drift_detector import DriftDetector
from bonus.b1_drift.embeddings_extractor import extract_embeddings


def test_bpe():
    tokenizer = BPETokenizer()
    with pytest.raises(RuntimeError):
        tokenizer.encode("a")
    with pytest.raises(ValueError):
        tokenizer.fit(["ab"], 0)
    tokenizer.fit(["low lower", "low lowest"], 25)
    assert tokenizer.decode(tokenizer.encode("  low  lower ")) == "low lower"
    with pytest.raises(KeyError):
        tokenizer.encode("z")
    with pytest.raises(KeyError):
        tokenizer.decode([-1])
    copy = tokenizer.vocab
    copy.clear()
    assert tokenizer.vocab
    tokenizer.fit(["abc"], 10)
    assert tokenizer.decode(tokenizer.encode("abc")) == "abc"


def test_smiles():
    tokenizer = SmilesTokenizer()
    assert tokenizer.tokenize("ClC(=O)[O-]Br") == ["Cl", "C", "(", "=", "O", ")", "[O-]", "Br"]
    with pytest.raises(RuntimeError):
        tokenizer.encode("C")
    tokenizer.fit(["ClC(=O)[O-]Br", "C1CC1"])
    assert [tokenizer.vocab[x] for x in tokenizer.SPECIAL_TOKENS] == list(range(4))
    assert tokenizer.decode(tokenizer.encode("ClC(=O)[O-]Br")) == "ClC(=O)[O-]Br"
    assert tokenizer.encode("N", add_special=False) == [1]
    assert tokenizer.decode([-1, 0, 1, 2, 3]) == ""


def test_embeddings():
    ids, mask = collate_fn([[1, 0], [], [2]], pad_id=0)
    assert ids.tolist() == [[1, 0], [0, 0], [2, 0]]
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    assert sinusoidal_positional_encoding(5, 7).shape == (5, 7)
    assert LearnablePositionalEmbedding(5, 7)(torch.zeros(2, 3, 7)).shape == (2, 3, 7)
    for kind in ("sinusoidal", "learnable"):
        model = TokenEmbeddingPipeline(10, 8, 5, pos_encoding=kind, dropout=0, layer_norm=False)
        assert model(ids).shape == (3, 2, 8)
        with pytest.raises(ValueError):
            model(torch.ones(1, 6, dtype=torch.long))


def test_attention():
    q = torch.randn(2, 3, 4)
    k = torch.randn(2, 5, 4)
    v = torch.randn(2, 5, 6)
    mask = torch.tensor([[[True, True, False, True, False]]] * 2)
    result, weights = scaled_dot_product_attention(q, k, v, mask)
    assert result.shape == (2, 3, 6)
    assert torch.count_nonzero(weights[..., [2, 4]]) == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3))
    model = MultiHeadAttention(4, 2)
    assert model(q, k, k, mask).shape == q.shape
    assert sum(p.numel() for p in model.parameters()) == 4 * (4**2 + 4)


def test_transformer_mask_none_and_explicit_padding():
    model = TransformerEncoder(20, 8, 2, 16, 2, 8, dropout=0).eval()
    ids = torch.tensor([[1, 2, 3, 0, 0]])
    seen = []
    handle = model.layers[0].register_forward_pre_hook(lambda module, args, kwargs: seen.append(kwargs["mask"]), with_kwargs=True)
    model(ids)
    assert seen[-1] is None
    masked = model(ids, ids != 0)
    assert seen[-1].shape == (1, 1, 5)
    handle.remove()
    torch.testing.assert_close(masked[:, :3], model(ids[:, :3]), atol=1e-6, rtol=1e-5)
    assert isinstance(model.final_norm, torch.nn.LayerNorm)
    block = TransformerEncoderBlock(8, 2, 16)
    assert sum(isinstance(m, torch.nn.Dropout) for m in block.modules()) == 3


def test_drift_bonus():
    torch.manual_seed(42)
    x = torch.randn(20, 4)
    y = x + 5
    assert mmd_rbf(x, x).item() == pytest.approx(0, abs=1e-6)
    assert mmd_rbf(x, y) > 0
    assert cosine_centroid_distance(x, x).item() == pytest.approx(0, abs=1e-6)
    assert sliced_wasserstein_distance(x, x, seed=2).item() == pytest.approx(0)
    torch.testing.assert_close(sliced_wasserstein_distance(x, y[:10], seed=2),
                               sliced_wasserstein_distance(y[:10], x, seed=2))
    detector = DriftDetector(metric="swd", window_size=10, threshold=1,
                             step=10, metric_kwargs={"seed": 1})
    detector.fit(x)
    result = detector.detect(torch.cat((x, y)))
    assert result["drift_detected"]
    assert result["drift_index"] is not None
    model = TransformerEncoder(20, 8, 2, 16, 1, 8)
    ids = torch.tensor([[1, 2, 0]])
    pooled = extract_embeddings(model, ids, ids != 0)
    assert pooled.shape == (1, 8) and model.training and not pooled.requires_grad
