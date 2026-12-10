"""Numerical and behavioral checks for sections 1–3 and official B1."""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from bonus.b1_drift.drift_detector import DriftDetector
from bonus.b1_drift.drift_metrics import (
    cosine_centroid_distance, mmd_rbf, sliced_wasserstein_distance,
)
from bonus.b1_drift.embedding_extractor import extract_embeddings
from modules.attention import MultiHeadAttention
from modules.embeddings import (
    LearnablePositionalEmbedding, TokenEmbeddingPipeline, sinusoidal_positional_encoding,
)
from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.transformer import TransformerEncoder, TransformerEncoderBlock


@pytest.fixture(autouse=True)
def small_cpu_run():
    torch.set_num_threads(1)
    torch.manual_seed(101)


def test_bpe_roundtrip_ordered_merges_refit_copy_oov_and_unfitted():
    tokenizer = BPETokenizer()
    for action in [lambda: tokenizer.encode("abc"), lambda: tokenizer.decode([])]:
        with pytest.raises(RuntimeError):
            action()
    with pytest.raises(ValueError):
        tokenizer.fit(["abc"], 0)
    corpus = ["low lower lowest", "low low low", "newer wider", "привет мир"]
    tokenizer.fit(corpus, 45)
    for text in corpus + [" low   low  ", ""]:
        assert tokenizer.decode(tokenizer.encode(text)) == " ".join(text.split())
    assert len(tokenizer.vocab) <= 45
    copied = tokenizer.vocab
    copied.clear()
    assert tokenizer.vocab
    with pytest.raises(KeyError):
        tokenizer.encode("$")
    with pytest.raises(KeyError):
        tokenizer.decode([-100])
    tokenizer.fit(["a a a"], 100)
    assert tokenizer.decode(tokenizer.encode("a a")) == "a a"
    assert len(tokenizer.vocab) == 1


def test_bpe_stops_at_target_or_when_no_pairs_remain():
    tokenizer = BPETokenizer()
    tokenizer.fit(["ab ab ac"], 4)
    assert tokenizer._merges == [("a", "b</w>")]
    assert len(tokenizer.vocab) == 4
    tokenizer.fit(["ab ab ac"], 100)
    assert tokenizer._merges == [("a", "b</w>"), ("a", "c</w>")]
    assert len(tokenizer.vocab) == 5


def test_smiles_tokens_roundtrip_unknowns_specials_and_refit():
    tokenizer = SmilesTokenizer()
    assert tokenizer.tokenize("ClC[C@@H](Br)[nH]C%12") == [
        "Cl", "C", "[C@@H]", "(", "Br", ")", "[nH]", "C", "%", "1", "2"
    ]
    with pytest.raises(RuntimeError):
        tokenizer.encode("C")
    with pytest.raises(RuntimeError):
        tokenizer.decode([])
    corpus = ["ClC[C@@H](Br)[nH]C%12", "CC(=O)[O-]", "C/C=C\\C"]
    tokenizer.fit(corpus)
    assert list(tokenizer.vocab)[:4] == tokenizer.SPECIAL_TOKENS
    assert list(tokenizer.vocab)[4:] == sorted(list(tokenizer.vocab)[4:])
    for smiles in corpus:
        ids = tokenizer.encode(smiles)
        assert ids[0] == 2 and ids[-1] == 3
        assert tokenizer.decode(ids) == smiles
        assert tokenizer.encode(smiles, False) == ids[1:-1]
    assert tokenizer.encode("Z", False) == [1]
    assert tokenizer.decode([2, 1, 99999, 3], skip_special=False) == "<bos><unk><eos>"
    copy = tokenizer.vocab
    copy.clear()
    assert tokenizer.vocab_size > 4
    tokenizer.fit([])
    assert tokenizer.vocab_size == 4


@pytest.mark.parametrize("d_model", [1, 2, 3, 8, 17])
def test_sinusoidal_encoding_matches_formula_for_odd_widths(d_model):
    pe = sinusoidal_positional_encoding(11, d_model)
    assert pe.dtype == torch.float32 and pe.shape == (11, d_model)
    for position in range(11):
        for column in range(d_model):
            angle = position / 10000 ** (2 * (column // 2) / d_model)
            expected = math.sin(angle) if column % 2 == 0 else math.cos(angle)
            assert pe[position, column].item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("length,width", [(0, 3), (4, 0), (-1, 4)])
def test_invalid_positional_sizes(length, width):
    with pytest.raises(ValueError):
        sinusoidal_positional_encoding(length, width)
    with pytest.raises(ValueError):
        LearnablePositionalEmbedding(length, width)


@pytest.mark.parametrize("kind", ["sinusoidal", "learnable"])
@pytest.mark.parametrize("layer_norm", [True, False])
def test_embedding_operation_order_padding_gradient_and_buffer(kind, layer_norm):
    pipeline = TokenEmbeddingPipeline(15, 5, 6, pos_encoding=kind,
                                      dropout=0, layer_norm=layer_norm, pad_idx=0)
    ids = torch.tensor([[2, 8, 0]])
    raw = pipeline.token_embedding(ids) * math.sqrt(5)
    if kind == "sinusoidal":
        positioned = raw + sinusoidal_positional_encoding(6, 5)[:3]
        assert "pe" in dict(pipeline.named_buffers()) and "pe" not in pipeline.state_dict()
    else:
        positioned = pipeline.pos_embedding(raw)
    torch.testing.assert_close(pipeline(ids), pipeline.layer_norm(positioned))
    pipeline(ids).square().sum().backward()
    assert pipeline.token_embedding.weight.grad[0].abs().sum() == 0
    if kind == "learnable":
        assert pipeline.pos_embedding.position_embeddings.grad is not None
    with pytest.raises(ValueError):
        pipeline(torch.ones(1, 7, dtype=torch.long))
    with pytest.raises(ValueError):
        LearnablePositionalEmbedding(2, 5)(torch.zeros(1, 3, 5))


def test_invalid_embedding_type_and_head_count():
    with pytest.raises(ValueError):
        TokenEmbeddingPipeline(10, 4, 6, pos_encoding="unknown")
    with pytest.raises(ValueError):
        MultiHeadAttention(7, 3)


@pytest.mark.parametrize("heads", [1, 3])
def test_multihead_cross_attention_matches_torch_with_copied_weights(heads):
    width = 12
    attention = MultiHeadAttention(width, heads)
    reference = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([attention.w_q.weight, attention.w_k.weight, attention.w_v.weight]))
        reference.in_proj_bias.copy_(torch.cat([attention.w_q.bias, attention.w_k.bias, attention.w_v.bias]))
        reference.out_proj.load_state_dict(attention.w_o.state_dict())
    query, key, value = torch.randn(2, 3, width), torch.randn(2, 5, width), torch.randn(2, 5, width)
    padding = torch.tensor([[False, False, False, True, True], [False, False, True, False, True]])
    actual = attention(query, key, value, (~padding).unsqueeze(1))
    expected, _ = reference(query, key, value, key_padding_mask=padding, need_weights=False)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert sum(p.numel() for p in attention.parameters()) == 4 * width * width + 4 * width


def test_block_pre_norm_order_residual_dropout_count_and_gradient():
    block = TransformerEncoderBlock(12, 3, 20, dropout=0)
    x = torch.randn(2, 5, 12, requires_grad=True)
    norm = block.norm1(x)
    first = x + block.self_attn(norm, norm, norm)
    expected = first + block.linear2(F.gelu(block.linear1(block.norm2(first))))
    torch.testing.assert_close(block(x), expected)
    assert sum(isinstance(m, nn.Dropout) for m in block.modules()) == 3
    block(x).square().mean().backward()
    assert x.grad.abs().sum() > 0
    assert all(p.grad is not None for p in block.parameters())
    with torch.no_grad():
        for module in block.modules():
            if isinstance(module, nn.Linear):
                module.weight.zero_()
                module.bias.zero_()
    torch.testing.assert_close(block(x), x, atol=0, rtol=0)


def encoder():
    return TransformerEncoder(30, 12, 3, 24, 2, 16, dropout=.3)


def test_encoder_mask_broadcasting_no_mask_and_final_norm():
    model = encoder().eval()
    ids = torch.tensor([[2, 5, 3, 0]])
    mask = ids != 0
    torch.testing.assert_close(model(ids, mask), model(ids, mask.unsqueeze(1)))
    torch.testing.assert_close(model(ids[:, :3], mask[:, :3]), model(ids, mask)[:, :3], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model(ids), model(ids, torch.ones_like(ids, dtype=torch.bool)))
    assert len(model.layers) == 2 and isinstance(model.final_norm, nn.LayerNorm)


@pytest.mark.parametrize("metric", [mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance])
@pytest.mark.parametrize("xshape,yshape", [((2, 3, 4), (2, 4)), ((0, 3), (3, 3)),
                                         ((2, 3), (2, 4)), ((2, 3), (0, 3))])
def test_drift_metric_input_validation(metric, xshape, yshape):
    with pytest.raises(ValueError):
        metric(torch.ones(xshape), torch.ones(yshape))


def test_mmd_matches_independent_pairwise_kernel_and_median_heuristic():
    x, y = torch.randn(9, 4, dtype=torch.float64), torch.randn(13, 4, dtype=torch.float64)
    joined = torch.cat([x, y])
    squared = (joined[:, None, :] - joined[None, :, :]).square().sum(-1)
    median = squared[torch.triu_indices(22, 22, offset=1).unbind()].median()
    gamma = 1 / (2 * median)
    kernel = torch.exp(-gamma * squared)
    expected = kernel[:9, :9].mean() - 2 * kernel[:9, 9:].mean() + kernel[9:, 9:].mean()
    torch.testing.assert_close(mmd_rbf(x, y), expected)
    torch.testing.assert_close(mmd_rbf(x, y), mmd_rbf(y, x))
    assert abs(mmd_rbf(x, x).item()) < 1e-12
    assert mmd_rbf(torch.ones(3, 2), torch.ones(4, 2)).item() == 0
    assert mmd_rbf(x, y, gamma=.2).item() >= -1e-12


def test_cosine_centroid_uses_specified_formula():
    x, y = torch.randn(9, 4), torch.randn(13, 4)
    expected = 1 - F.cosine_similarity(x.mean(0), y.mean(0), dim=0, eps=1e-12)
    torch.testing.assert_close(cosine_centroid_distance(x, y), expected)
    assert cosine_centroid_distance(torch.ones(3, 2), -torch.ones(3, 2)).item() == pytest.approx(2)


def test_swd_quantile_resampling_local_rng_dtype_and_symmetry():
    x = torch.tensor([[0.], [2.]], dtype=torch.float64)
    y = torch.tensor([[0.], [1.], [2.]], dtype=torch.float64)
    before = torch.random.get_rng_state().clone()
    assert sliced_wasserstein_distance(x, y, seed=2).item() == pytest.approx(0, abs=1e-12)
    assert torch.equal(before, torch.random.get_rng_state())
    assert sliced_wasserstein_distance(x[:1], y, seed=2).item() == pytest.approx(1)
    a, b = torch.randn(7, 3, dtype=torch.float64), torch.randn(11, 3, dtype=torch.float64)
    first = sliced_wasserstein_distance(a, b, seed=42)
    assert first.dtype == a.dtype
    torch.testing.assert_close(first, sliced_wasserstein_distance(b, a, seed=42))
    assert first.item() > 0
    assert sliced_wasserstein_distance(a, a, seed=42).item() == 0
    with pytest.raises(ValueError):
        sliced_wasserstein_distance(a, b, n_projections=0)


@pytest.mark.parametrize("mode", [True, False])
@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_embedding_extractor_restores_mode_detaches_and_respects_padding(mode, pooling):
    model = encoder().train(mode)
    ids = torch.tensor([[2, 5, 3, 0]])
    result = extract_embeddings(model, ids, ids != 0, pooling)
    assert model.training == mode and not result.requires_grad
    torch.testing.assert_close(result, extract_embeddings(model, ids[:, :3], ids[:, :3] != 0, pooling), atol=1e-6, rtol=1e-5)
    if pooling == "mean":
        zero = extract_embeddings(model, ids, torch.zeros_like(ids, dtype=torch.bool))
        assert torch.isfinite(zero).all() and (zero == 0).all()
    with pytest.raises(ValueError):
        extract_embeddings(model, ids, ids != 0, pooling="other")


def test_embedding_extractor_restores_mode_after_forward_exception():
    class Broken(nn.Module):
        def forward(self, *args):
            raise RuntimeError("forward failed")
    model = Broken().train()
    with pytest.raises(RuntimeError, match="forward failed"):
        extract_embeddings(model, torch.ones(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool))
    assert model.training


def test_detector_adaptive_threshold_all_pairs_discarded_tail_and_strict_comparison():
    ref = torch.randn(23, 3)
    detector = DriftDetector(metric="swd", window_size=5, step=3, metric_kwargs={"seed": 5})
    detector.fit(ref)
    windows = list(ref[:20].split(5))
    distances = torch.tensor([sliced_wasserstein_distance(windows[i], windows[j], seed=5)
                              for i in range(4) for j in range(i + 1, 4)], dtype=torch.float64)
    assert detector._fitted_threshold == pytest.approx((distances.mean() + 3 * distances.std(unbiased=False)).item())
    stream = torch.randn(17, 3)
    result = detector.detect(stream)
    expected = [sliced_wasserstein_distance(stream[i:i + 5], ref, seed=5).item() for i in range(0, 13, 3)]
    assert result["distances"] == pytest.approx(expected)
    index = next((i * 3 for i, d in enumerate(expected) if d > result["threshold"]), None)
    assert result["drift_index"] == index
    assert result["drift_detected"] == (index is not None)
    constant = DriftDetector(metric="swd", window_size=3, threshold=0, metric_kwargs={"seed": 5})
    constant.fit(torch.zeros(3, 1))
    assert not constant.detect(torch.zeros(6, 1))["drift_detected"]
    shifted = constant.detect(torch.cat([torch.zeros(6, 1), torch.ones(6, 1)]))
    assert shifted["drift_index"] == 4 and len(shifted["distances"]) == 10
    assert constant.detect(torch.zeros(2, 1))["distances"] == []


def test_detector_two_reference_windows_and_validation():
    detector = DriftDetector(window_size=3)
    with pytest.raises(RuntimeError):
        detector.detect(torch.zeros(3, 2))
    for ref in [torch.zeros(2, 3), torch.zeros(3, 2), torch.zeros(3, 2, 1)]:
        with pytest.raises(ValueError):
            detector.fit(ref)
    ref = torch.randn(6, 2)
    detector.fit(ref)
    assert detector._fitted_threshold == pytest.approx(mmd_rbf(ref[:3], ref[3:]).item())
    with pytest.raises(ValueError):
        detector.detect(torch.zeros(3, 4))
    with pytest.raises(ValueError):
        detector.detect(torch.zeros(3, 2, 1))
