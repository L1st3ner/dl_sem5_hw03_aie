"""Offline checks for the contracts stated in docs/homework_nlp.md."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from modules.attention import MultiHeadAttention, scaled_dot_product_attention
from modules.embeddings import collate_fn
from modules.text_classifier import TextClassifier, masked_mean_pooling
from scripts import train_text as training


@pytest.fixture(autouse=True)
def small_cpu_run():
    torch.set_num_threads(1)
    torch.manual_seed(7)


def test_mean_excludes_padding_and_empty_rows_and_has_correct_gradient():
    hidden = torch.tensor([[[1., 2.], [3., 6.], [100., 100.]],
                           [[5., 8.], [3., 2.], [0., 0.]]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    result = masked_mean_pooling(hidden, mask)
    torch.testing.assert_close(result, torch.tensor([[2., 4.], [0., 0.]]))
    result.sum().backward()
    expected = torch.zeros_like(hidden)
    expected[0, :2] = .5
    torch.testing.assert_close(hidden.grad, expected)


@pytest.mark.parametrize("shape,mask_shape", [((2, 3), (2, 3)), ((2, 3, 4), (2, 3, 1)),
                                           ((2, 3, 4), (1, 3)), ((2, 3, 4), (2, 4))])
def test_pooling_rejects_mismatched_shapes(shape, mask_shape):
    with pytest.raises(ValueError):
        masked_mean_pooling(torch.randn(shape), torch.ones(mask_shape, dtype=torch.bool))


def test_collate_preserves_actual_positions_even_if_token_equals_pad_id():
    ids, mask = collate_fn([[9, 0], [5], []], pad_id=0)
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    assert ids.tolist() == [[9, 0], [5, 0], [0, 0]]
    assert mask.tolist() == [[True, True], [True, False], [False, False]]
    with pytest.raises(ValueError):
        collate_fn([])
    batch = training.batch_collate([([2, 8, 3], 7), ([2, 3], 1)], 0)
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"].dtype == torch.long
    assert batch["labels"].tolist() == [7, 1]


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_real_scratch_encoder_padding_invariance_and_embedding_gradient(pooling):
    model = TextClassifier(40, 4, d_model=12, num_heads=3, d_ff=24,
                           num_layers=2, max_len=12, pad_idx=0, pooling=pooling)
    model.eval()
    short = torch.tensor([[2, 8, 3]])
    padded = torch.tensor([[2, 8, 3, 0, 0]])
    torch.testing.assert_close(model(short), model(padded), atol=1e-6, rtol=1e-5)
    model(short).square().sum().backward()
    assert model.encoder.embedding.token_embedding.weight.grad[8].abs().sum() > 0
    assert model.encoder.embedding.token_embedding.weight.grad[0].abs().sum() == 0
    assert model(short).shape == (1, 4)
    assert sum(p.numel() for p in model.parameters()) == (
        sum(p.numel() for p in model.encoder.parameters()) + 12 * 4 + 4
    )


def test_attention_matches_torch_and_fully_masked_rows_are_finite():
    q, k, v = [torch.randn(2, 3, 5, 4, requires_grad=True) for _ in range(3)]
    mask = torch.tensor([[[[True, True, False, False, False]]],
                         [[[True, False, True, True, False]]]])
    result, weights = scaled_dot_product_attention(q, k, v, mask)
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(result, reference)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 3, 5))
    empty, weights = scaled_dot_product_attention(q, k, v, torch.zeros_like(mask))
    assert torch.isfinite(empty).all()
    torch.testing.assert_close(weights, torch.full_like(weights, 1. / k.size(-2)))
    result.sum().backward()
    assert q.grad.abs().sum() > 0


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(30, 8)
        self.received_mask = None

    def forward(self, input_ids, attention_mask):
        self.received_mask = attention_mask
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_pretrained_pooling_mask_forwarding_and_parameter_count(pooling):
    backbone = TinyBackbone()
    model = training.PretrainedTextClassifier(backbone, 4, pooling, dropout=0)
    ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    mask = ids != 0
    hidden = backbone.embedding(ids)
    pooled = hidden[:, 0] if pooling == "cls" else masked_mean_pooling(hidden, mask)
    torch.testing.assert_close(model(ids, mask), model.head(pooled))
    assert backbone.received_mask is mask
    assert sum(p.numel() for p in model.parameters()) == 30 * 8 + 8 * 4 + 4


@pytest.mark.parametrize("cls", [TextClassifier, training.PretrainedTextClassifier])
def test_invalid_pooling_is_rejected_at_construction(cls):
    with pytest.raises(ValueError):
        if cls is TextClassifier:
            cls(20, 2, pooling="invalid")
        else:
            cls(TinyBackbone(), 2, pooling="invalid")


@pytest.mark.parametrize("freeze", [True, False])
def test_encoder_freeze_uses_head_prefix_and_prints_counts(monkeypatch, capsys, freeze):
    monkeypatch.setattr(training.AutoModel, "from_pretrained", lambda _: TinyBackbone())
    model = training.get_pretrained_encoder(4, freeze_backbone=freeze)
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == (not freeze or name.startswith("head."))
    output = capsys.readouterr().out
    assert "Total parameters:" in output and "Trainable parameters:" in output


class Split:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, column):
        return [row[column] for row in self.rows]

    def shuffle(self, seed):
        order = np.random.default_rng(seed).permutation(len(self.rows))
        return Split([self.rows[int(i)] for i in order])

    def select(self, indices):
        return Split([self.rows[i] for i in indices])


class Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, truncation, max_length):
        return {"input_ids": [[1, 2, 3][:max_length] for _ in texts]}


@pytest.mark.parametrize("fast", [False, True])
def test_dataloaders_counts_shuffling_and_last_batch(monkeypatch, fast):
    counts = {"train": 515, "validation": 259, "test": 261}
    dataset = {name: Split([{"id": str(i), "text": "фраза", "label": "alarm"}
                            for i in range(count)]) for name, count in counts.items()}
    monkeypatch.setattr(training, "load_dataset", lambda *a: dataset)
    loaders = training.get_dataloaders(Tokenizer(), batch_size=64, num_workers=0, fast=fast)
    for (name, count), loader in zip(counts.items(), loaders):
        assert len(loader.dataset) == (min(count, training.FAST_SUBSET[name]) if fast else count)
        assert loader.drop_last == (name == "train")
        assert isinstance(loader.sampler, RandomSampler if name == "train" else SequentialSampler)
        assert loader.collate_fn.keywords == {"pad_id": 0}
        if name != "train":
            assert sum(batch["labels"].numel() for batch in loader) == len(loader.dataset)


def test_training_reproducibility_learning_and_frozen_parameters(monkeypatch):
    rows = [([1, 3, 4], 0), ([2, 5, 6], 1)] * 16
    loader = DataLoader(rows, batch_size=8, shuffle=True, collate_fn=lambda b: training.batch_collate(b, 0))
    model = training.PretrainedTextClassifier(TinyBackbone(), 2, dropout=.1)
    for p in model.backbone.parameters():
        p.requires_grad = False
    initial = copy.deepcopy(model)
    frozen_before = model.backbone.embedding.weight.detach().clone()
    calls = []
    real_optimizer = training.AdamW

    def checked_optimizer(params, **kwargs):
        params = list(params)
        assert {id(p) for p in params} == {id(p) for p in model.head.parameters()}
        assert kwargs["weight_decay"] == .01
        calls.append("optimizer")
        return real_optimizer(params, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(training, "AdamW", checked_optimizer)
        history = training.train(model, loader, loader, epochs=8, lr=.1, device="cpu", seed=42)
    second = training.train(initial, loader, loader, epochs=8, lr=.1, device="cpu", seed=42)
    assert history == second
    assert set(history) == {"train_loss", "val_loss", "val_acc"}
    assert all(len(v) == 8 for v in history.values())
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["val_acc"][-1] == 1.0
    assert calls == ["optimizer"]
    torch.testing.assert_close(model.backbone.embedding.weight, frozen_before, atol=0, rtol=0)
    assert not model.training


def test_train_weighted_loss_and_scheduler_step_per_epoch(monkeypatch):
    class FixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = nn.Parameter(torch.tensor(0.))

        def forward(self, input_ids, attention_mask):
            positive = input_ids[:, 0].float() + self.offset
            return torch.stack([positive, -positive], dim=1)

    rows = [([3], 0), ([3], 0), ([3], 1)]
    loader = DataLoader(rows, batch_size=2, collate_fn=lambda b: training.batch_collate(b, 0))
    model = FixedModel()
    expected = nn.CrossEntropyLoss()(torch.tensor([[3., -3.]] * 3), torch.tensor([0, 0, 1])).item()
    steps = []
    real_scheduler = training.CosineAnnealingLR

    class CountingScheduler(real_scheduler):
        def step(self, *a, **kw):
            if self.last_epoch >= 0:
                steps.append(1)
            return super().step(*a, **kw)

    monkeypatch.setattr(training, "CosineAnnealingLR", CountingScheduler)
    history = training.train(model, loader, loader, epochs=3, lr=0, device="cpu")
    assert history["train_loss"] == pytest.approx([expected] * 3)
    assert len(steps) == 3


def test_collect_predictions_and_evaluate_preserve_all_examples():
    rows = [([1, 2], 0), ([3], 1), ([5, 6, 7], 2)]
    loader = DataLoader(rows, batch_size=2, collate_fn=lambda b: training.batch_collate(b, 0))
    model = training.PretrainedTextClassifier(TinyBackbone(), 3)
    preds, labels = training.collect_predictions(model, loader, "cpu")
    assert labels.tolist() == [0, 1, 2]
    loss, acc = training.evaluate(model, loader, nn.CrossEntropyLoss(), "cpu")
    assert np.isfinite(loss) and acc == float(np.mean(preds == labels))
