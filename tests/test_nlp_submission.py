"""Regression checks for the NLP classifier, training and submitted artifacts."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from modules.text_classifier import TextClassifier, masked_mean_pooling
from scripts import train_text as training


def test_pooling_formula_and_gradients():
    hidden = torch.randn(3, 5, 7, requires_grad=True)
    mask = torch.tensor([[True, True, False, False, True],
                         [False] * 5, [True] * 5])
    expected = torch.stack([hidden[0, mask[0]].mean(0),
                            torch.zeros(7), hidden[2].mean(0)])
    result = masked_mean_pooling(hidden, mask)
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    assert torch.count_nonzero(hidden.grad[1]) == 0
    assert torch.count_nonzero(hidden.grad[0, ~mask[0]]) == 0
    with pytest.raises(ValueError):
        masked_mean_pooling(hidden, mask[:, :-1])


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_classifier_padding_and_parameter_count(pooling):
    model = TextClassifier(20, 3, 8, 2, 16, 1, 8, 0., 0, pooling).eval()
    x = torch.tensor([[1, 2, 3]])
    padded = torch.tensor([[1, 2, 3, 0, 0]])
    torch.testing.assert_close(model(x), model(padded), atol=1e-6, rtol=1e-5)
    assert model(x).shape == (1, 3)
    assert sum(p.numel() for p in model.parameters()) == (
        sum(p.numel() for p in model.encoder.parameters()) + 8 * 3 + 3
    )


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.emb = nn.Embedding(20, 4)

    def forward(self, input_ids, attention_mask):
        assert attention_mask.shape == input_ids.shape
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


@pytest.mark.parametrize("freeze", [True, False])
def test_pretrained_freezing(monkeypatch, freeze):
    monkeypatch.setattr(training.AutoModel, "from_pretrained", lambda *a, **k: TinyBackbone())
    model = training.get_pretrained_encoder(3, freeze_backbone=freeze)
    assert all(p.requires_grad == (not freeze or name.startswith("head."))
               for name, p in model.named_parameters())
    ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
    assert model(ids, ids != 0).shape == (2, 3)


def test_dataloaders_and_fast_subset(monkeypatch):
    from datasets import Dataset
    ds = Dataset.from_dict({
        "id": [str(i) for i in range(600)],
        "label": ["alarm"] * 600,
        "text": ["a b"] * 600,
    })
    monkeypatch.setattr(training, "load_dataset",
                        lambda *a: {"train": ds, "validation": ds, "test": ds})

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, texts, truncation, max_length):
            assert truncation
            return {"input_ids": [[1, 2, 3][:max_length] for _ in texts]}

    train, val, test = training.get_dataloaders(Tokenizer(), batch_size=64,
                                                 num_workers=0, fast=True)
    assert [len(x.dataset) for x in (train, val, test)] == [512, 256, 256]
    assert isinstance(train.sampler, RandomSampler) and train.drop_last
    assert all(isinstance(x.sampler, SequentialSampler) and not x.drop_last for x in (val, test))
    batch = next(iter(test))
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["attention_mask"].dtype == torch.bool
    assert batch["input_ids"].dtype == batch["labels"].dtype == torch.long


def test_training_history():
    torch.manual_seed(42)
    model = TextClassifier(10, 2, 8, 2, 16, 1, 8, 0., 0)
    examples = [([1, 1], 0), ([2, 2], 1)] * 8
    loader = DataLoader(examples, batch_size=8,
                        collate_fn=lambda b: training.batch_collate(b, 0))
    hist = training.train(model, loader, loader, epochs=3, lr=0.01, device="cpu")
    assert set(hist) == {"train_loss", "val_loss", "val_acc"}
    assert all(len(v) == 3 for v in hist.values())
    assert hist["train_loss"][-1] < hist["train_loss"][0]


@pytest.mark.parametrize("mode,threshold", [
    ("scratch", .70), ("frozen", .60), ("finetune", .85),
])
def test_submitted_artifacts(mode, threshold):
    directory = Path(__file__).resolve().parents[1] / "results" / "nlp" / mode
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    config = metrics["config"]
    for key, value in {"epochs": 10, "batch_size": 64, "max_len": 64,
                       "seed": 42, "pooling": "mean", "fast": False}.items():
        assert config[key] == value
    assert config["lr"] == (5e-5 if mode == "finetune" else 1e-3)
    assert config["freeze_backbone"] == (mode == "frozen")
    for key in ("train_loss", "val_loss", "val_acc"):
        assert len(metrics[key]) == 10
        assert torch.isfinite(torch.tensor(metrics[key])).all()
    with (directory / "predictions.csv").open(newline="", encoding="utf-8") as file:
        predictions = list(csv.DictReader(file))
    assert len(predictions) == len({row["id"] for row in predictions}) == 2974
    accuracy = sum(row["label"] == row["pred"] for row in predictions) / len(predictions)
    assert accuracy == pytest.approx(metrics["test_acc"], abs=1e-6)
    assert accuracy >= threshold
    for name in ("loss_curve.png", "confusion_matrix.png"):
        with Image.open(directory / name) as image:
            image.verify()
