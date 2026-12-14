import copy
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from modules.tokenization import BPETokenizer, SmilesTokenizer
from modules.embeddings import collate_fn, sinusoidal_positional_encoding, LearnablePositionalEmbedding, TokenEmbeddingPipeline
from modules.attention import scaled_dot_product_attention, MultiHeadAttention
from modules.transformer import TransformerEncoder, TransformerEncoderBlock
from modules.text_classifier import TextClassifier, masked_mean_pooling
from scripts import train_text as text
from bonus.b1_drift.drift_metrics import mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance
from bonus.b1_drift.drift_detector import DriftDetector
from bonus.b1_drift.embeddings_extractor import extract_embeddings
from bonus.b3_smiles.smiles_dataset import ESOLDataset
from bonus.b3_smiles.smiles_model import BagOfTokensBaseline, SmilesTransformerRegressor
from bonus.b3_smiles.train_smiles import train_regressor
from bonus.b3_smiles._esol_data import esol_collate_fn


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)
    torch.set_num_threads(2)


def test_bpe_roundtrip_merges_and_errors():
    tok = BPETokenizer()
    for method, argument in [(tok.encode, 'a'), (tok.decode, [0])]:
        with pytest.raises(RuntimeError): method(argument)
    with pytest.raises(ValueError): tok.fit(['abc'], 0)
    corpus = ['low lower lowest', 'newer wider', 'low low low', '  lower   low ']
    tok.fit(corpus, 100)
    assert tok._merges[0] == ('l', 'o')
    for s in corpus: assert tok.decode(tok.encode(s)) == ' '.join(s.split())
    assert tok.encode('') == []
    with pytest.raises(KeyError): tok.encode('🦉')
    with pytest.raises(KeyError): tok.decode([-1])
    vocab = tok.vocab
    vocab.clear()
    assert tok.vocab
    tok.fit(['ab ab'], 20)
    assert tok.decode(tok.encode('ab')) == 'ab'


def test_smiles_special_tokens_and_unknowns():
    tok = SmilesTokenizer()
    with pytest.raises(RuntimeError): tok.encode('CC')
    corpus = ['ClCBr', '[C@@H](O)[nH]', 'C1=CC=CC=C1', 'C/C=C\\C']
    tok.fit(corpus)
    assert list(tok.vocab)[:4] == tok.SPECIAL_TOKENS
    assert list(tok.vocab)[4:] == sorted(list(tok.vocab)[4:])
    for s in corpus: assert tok.decode(tok.encode(s)) == s
    assert tok.tokenize('ClCBr') == ['Cl', 'C', 'Br']
    assert tok.encode('Z', False) == [1]
    assert tok.decode([2, 1, 999, 3]) == ''
    assert tok.decode([2, 1, 999, 3], False) == '<bos><unk><eos>'
    v = tok.vocab
    v.clear()
    assert tok.vocab_size > 4


@pytest.mark.parametrize('d', [1, 2, 7, 16])
def test_positional_encoding_reference(d):
    pe = sinusoidal_positional_encoding(9, d)
    reference = torch.tensor([[__import__('math').sin(p / 10000 ** (2 * (j // 2) / d)) if j % 2 == 0 else __import__('math').cos(p / 10000 ** (2 * (j // 2) / d)) for j in range(d)] for p in range(9)])
    torch.testing.assert_close(pe, reference)
    assert pe.dtype == torch.float32
    for bad in [(0, d), (9, 0)]:
        with pytest.raises(ValueError): sinusoidal_positional_encoding(*bad)
    learn = LearnablePositionalEmbedding(9, d)
    x = torch.zeros(2, 5, d)
    learn(x).sum().backward()
    assert all(p.grad is not None for p in learn.parameters())
    with pytest.raises(ValueError): learn(torch.zeros(1, 10, d))


def test_collate_empty_and_real_pad_ids():
    ids, mask = collate_fn([[0, 4], [], [5]], pad_id=9)
    assert ids.tolist() == [[0, 4], [9, 9], [5, 9]]
    assert mask.tolist() == [[True, True], [False, False], [True, False]]
    assert collate_fn([[], []])[0].shape == (2, 0)
    with pytest.raises(ValueError): collate_fn([])


@pytest.mark.parametrize('pos', ['sinusoidal', 'learnable'])
def test_embedding_operation_order(pos):
    pipeline = TokenEmbeddingPipeline(20, 7, 8, pos_encoding=pos, dropout=0, layer_norm=False)
    ids = torch.tensor([[1, 2, 0]])
    raw = pipeline.token_embedding(ids) * 7 ** .5
    expected = raw + pipeline.pe[:3] if pos == 'sinusoidal' else pipeline.position_embedding(raw)
    torch.testing.assert_close(pipeline(ids), expected)
    assert isinstance(pipeline.layer_norm, nn.Identity)
    if pos == 'sinusoidal': assert 'pe' not in pipeline.state_dict()
    with pytest.raises(ValueError): pipeline(torch.ones(1, 9, dtype=torch.long))


def test_attention_reference_mask_and_gradient():
    q = torch.randn(2, 3, 5, 4, dtype=torch.double, requires_grad=True)
    k = torch.randn(2, 3, 7, 4, dtype=torch.double, requires_grad=True)
    v = torch.randn(2, 3, 7, 6, dtype=torch.double, requires_grad=True)
    mask = torch.tensor([True, True, False, True, False, True, True]).reshape(1, 1, 1, 7)
    out, weights = scaled_dot_product_attention(q, k, v, mask)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
    assert torch.equal(weights[..., 2], torch.zeros_like(weights[..., 2]))
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
    out.square().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))
    assert torch.autograd.gradcheck(lambda a, b, c: scaled_dot_product_attention(a, b, c, mask)[0], (q, k, v))


def test_multihead_matches_torch_cross_attention():
    custom = MultiHeadAttention(12, 3).double()
    reference = nn.MultiheadAttention(12, 3, dropout=0, batch_first=True).double()
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([custom.w_q.weight, custom.w_k.weight, custom.w_v.weight]))
        reference.in_proj_bias.copy_(torch.cat([custom.w_q.bias, custom.w_k.bias, custom.w_v.bias]))
        reference.out_proj.load_state_dict(custom.w_o.state_dict())
    q, k, v = torch.randn(2, 4, 12, dtype=torch.double), torch.randn(2, 6, 12, dtype=torch.double), torch.randn(2, 6, 12, dtype=torch.double)
    mask = torch.ones(2, 1, 6, dtype=torch.bool)
    mask[:, :, -2:] = False
    expected = reference(q, k, v, key_padding_mask=~mask[:, 0], need_weights=False)[0]
    torch.testing.assert_close(custom(q, k, v, mask), expected)
    with pytest.raises(ValueError): MultiHeadAttention(11, 3)


def test_block_residual_and_encoder_padding():
    block = TransformerEncoderBlock(12, 3, 24, dropout=0)
    x = torch.randn(2, 5, 12)
    for m in block.modules():
        if isinstance(m, nn.Linear):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
    torch.testing.assert_close(block(x), x)
    enc = TransformerEncoder(30, 12, 3, 24, 2, 20, dropout=0).eval()
    short = torch.tensor([[1, 2, 3]])
    padded = torch.tensor([[1, 2, 3, 0, 0]])
    torch.testing.assert_close(enc(short, short.ne(0)), enc(padded, padded.ne(0))[:, :3])
    enc(short, short.ne(0)).square().sum().backward()
    assert all(p.grad is not None for p in enc.parameters())


@pytest.mark.parametrize('pooling', ['mean', 'cls'])
def test_text_classifier_gradients_and_padding(pooling):
    m = TextClassifier(50, 18, d_model=12, num_heads=3, d_ff=24, num_layers=2, dropout=0, pooling=pooling).eval()
    a = torch.tensor([[2, 3, 4]])
    b = torch.tensor([[2, 3, 4, 0, 0]])
    torch.testing.assert_close(m(a), m(b))
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in m.encoder.parameters()) + 12 * 18 + 18
    m(a).sum().backward()
    assert m.encoder.embedding.token_embedding.weight.grad.abs().sum() > 0
    h = torch.randn(2, 3, 12, requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    pooled = masked_mean_pooling(h, mask)
    torch.testing.assert_close(pooled[0], h[0, :2].mean(0))
    assert torch.equal(pooled[1], torch.zeros(12))
    pooled.sum().backward()
    assert h.grad[0, 2].abs().sum() == 0
    with pytest.raises(ValueError): masked_mean_pooling(h, mask[:, :2])


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(30, 8)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_pretrained_freezing_and_reproducible_training():
    with patch.object(text.AutoModel, 'from_pretrained', side_effect=lambda *a, **k: TinyBackbone()):
        frozen = text.get_pretrained_encoder(2)
        assert all(p.requires_grad == name.startswith('head.') for name, p in frozen.named_parameters())
        full = text.get_pretrained_encoder(2, False)
        assert all(p.requires_grad for p in full.parameters())
    examples = [([1, 2], 0), ([3, 4], 1)] * 16
    loader = DataLoader(examples, batch_size=7, shuffle=True, collate_fn=partial(text.batch_collate, pad_id=0))
    model = text.PretrainedTextClassifier(TinyBackbone(), 2, dropout=0)
    second = copy.deepcopy(model)
    optimizer = text.AdamW
    scheduler = text.CosineAnnealingLR
    with patch.object(text, 'AdamW', wraps=optimizer) as opt, patch.object(text, 'CosineAnnealingLR', wraps=scheduler) as sched:
        first = text.train(model, loader, loader, epochs=5, lr=.05, device='cpu')
        assert opt.call_count == 1 and sched.call_count == 1
    again = text.train(second, loader, loader, epochs=5, lr=.05, device='cpu')
    assert first == again
    assert first['train_loss'][-1] < first['train_loss'][0]
    assert first['val_acc'][-1] == 1


def test_dataloaders_and_fast_subset():
    from datasets import Dataset
    split = Dataset.from_dict({'id': [str(i) for i in range(600)], 'text': ['a'] * 600, 'label': ['alarm'] * 600})
    tokenizer = SimpleNamespace(pad_token_id=0)

    class Tokenizer:
        pad_token_id = 0
        def __call__(self, texts, **kwargs): return {'input_ids': [[1, 2] for _ in texts]}

    with patch.object(text, 'load_dataset', return_value={s: split for s in ('train', 'validation', 'test')}):
        loaders = text.get_dataloaders(Tokenizer(), num_workers=0, fast=True)
    assert [len(l.dataset) for l in loaders] == [512, 256, 256]
    assert isinstance(loaders[0].sampler, RandomSampler) and loaders[0].drop_last
    assert all(isinstance(l.sampler, SequentialSampler) and not l.drop_last for l in loaders[1:])
    batch = next(iter(loaders[0]))
    assert batch['attention_mask'].dtype == torch.bool
    assert batch['labels'].dtype == torch.long


@pytest.mark.parametrize('metric', [mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance])
def test_drift_metric_reference_properties(metric):
    x = torch.randn(20, 5, dtype=torch.double) + 2
    y = torch.randn(25, 5, dtype=torch.double) - 2
    kwargs = {'seed': 4} if metric is sliced_wasserstein_distance else {}
    assert abs(metric(x, x, **kwargs).item()) < 1e-10
    torch.testing.assert_close(metric(x, y, **kwargs), metric(y, x, **kwargs))
    assert metric(x, y, **kwargs) > 0
    for bad_x, bad_y in [(x[:0], y), (x, y[:, :3]), (x[0], y)]:
        with pytest.raises(ValueError): metric(bad_x, bad_y, **kwargs)
    if metric is sliced_wasserstein_distance:
        state = torch.get_rng_state()
        metric(x, y, seed=7)
        assert torch.equal(state, torch.get_rng_state())
    if metric is mmd_rbf:
        gamma = .3
        kernel = lambda a, b: torch.exp(-gamma * torch.cdist(a, b).square()).mean()
        torch.testing.assert_close(metric(x, y, gamma=gamma), kernel(x, x) - 2 * kernel(x, y) + kernel(y, y))


def test_drift_detector_threshold_and_detection():
    reference = torch.zeros(60, 3)
    detector = DriftDetector(metric='swd', window_size=20, step=10, metric_kwargs={'seed': 42})
    with pytest.raises(RuntimeError): detector.detect(reference)
    detector.fit(reference)
    assert detector._fitted_threshold == 0
    assert not detector.detect(reference)['drift_detected']
    shifted = torch.cat((reference, torch.ones(40, 3) * 5))
    result = detector.detect(shifted)
    assert result['drift_detected'] and result['drift_index'] == 50
    assert len(result['distances']) == 9
    assert detector.detect(reference[:5])['distances'] == []
    detector = DriftDetector(window_size=20, threshold=.1)
    detector.fit(reference)
    assert detector._fitted_threshold == .1
    with pytest.raises(ValueError): detector.detect(torch.zeros(20, 4))


def test_extract_embeddings_restores_mode_even_on_error():
    model = TransformerEncoder(30, 12, 3, 24, 1, 20, dropout=.3).train()
    ids = torch.tensor([[1, 2, 3]])
    output = extract_embeddings(model, ids, ids.ne(0))
    assert model.training and not output.requires_grad
    padded = torch.tensor([[1, 2, 3, 0, 0]])
    torch.testing.assert_close(output, extract_embeddings(model, padded, padded.ne(0)))
    with patch.object(model, 'forward', side_effect=RuntimeError('test')):
        with pytest.raises(RuntimeError): extract_embeddings(model, ids, ids.ne(0))
    assert model.training


def test_smiles_models_dataset_and_training():
    tok = SmilesTokenizer()
    tok.fit(['CCO', 'OCC', 'CCCC'])
    dataset = ESOLDataset(['CCO', 'CCCC'] * 16, [0., 1.] * 16, tok)
    item = dataset[0]
    assert item['target'].shape == () and item['input_ids'].dtype == torch.long
    loader = DataLoader(dataset, batch_size=8, collate_fn=partial(esol_collate_fn, pad_token_id=0))
    model = BagOfTokensBaseline(tok.vocab_size)
    a, mask = collate_fn([tok.encode('CCO'), tok.encode('OCC')])
    torch.testing.assert_close(model(a, mask)[0], model(a, mask)[1])
    history = train_regressor(model, loader, loader, 8, lr=.1)
    assert history['train_loss'][-1] < history['train_loss'][0] and model.training
    transformer = SmilesTransformerRegressor(tok.vocab_size, d_model=12, num_heads=3, d_ff=24, num_layers=1)
    assert transformer(a, mask).shape == (2, 1)
    with pytest.raises(ValueError): train_regressor(model, loader, loader, 0)
    with pytest.raises(ValueError): BagOfTokensBaseline(0)
    with pytest.raises(ValueError): ESOLDataset(['bad'], [1.], SimpleNamespace(encode=lambda *a, **k: []))[0]
