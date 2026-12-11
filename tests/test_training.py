"""Изолированные проверки загрузчиков, классификатора и цикла обучения.

Используются настоящий PyTorch и небольшие тестовые HF-объекты.
При отсутствии внешних библиотек подменяются только их интерфейсы импорта;
производственные модули и код обучения не заменяются.
"""

import copy
import importlib.util
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler


@pytest.fixture(scope="module")
def training():
    stubs = {}
    optional = {
        "datasets": ["load_dataset"],
        "transformers": ["AutoModel", "AutoTokenizer"],
        "matplotlib": [], "matplotlib.pyplot": [],
        "sklearn": [], "sklearn.metrics": ["confusion_matrix", "ConfusionMatrixDisplay"],
        "tqdm": ["tqdm"],
    }
    for name, attributes in optional.items():
        parent = name.split(".")[0]
        if parent in stubs or importlib.util.find_spec(parent) is None:
            module = ModuleType(name)
            for attribute in attributes:
                setattr(module, attribute, Mock())
            stubs[name] = module
    spec = importlib.util.spec_from_file_location("_training_under_test", Path(__file__).parents[1] / "scripts/train_text.py")
    module = importlib.util.module_from_spec(spec)
    if not stubs:
        spec.loader.exec_module(module)
    else:
        with patch.dict(sys.modules, stubs):
            spec.loader.exec_module(module)
    module.tqdm = lambda loader, **kwargs: loader
    return module


class FakeSplit:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        return [row[key] for row in self.rows]

    def shuffle(self, seed):
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return FakeSplit(rows)

    def select(self, indices):
        return FakeSplit([self.rows[i] for i in indices])


class FakeTokenizer:
    pad_token_id = 9

    def __call__(self, texts, truncation, max_length):
        assert truncation
        return {"input_ids": [[2] + [4] * min(len(text.split()), max_length - 2) + [3] for text in texts]}


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(30, 8)
        self.dropout = nn.Dropout(.2)

    def forward(self, input_ids, attention_mask):
        assert attention_mask.dtype == torch.bool
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


def test_batch_uses_shared_collate_and_nonzero_padding(training):
    with patch.object(training, "collate_fn", wraps=training.collate_fn) as collate:
        batch = training.batch_collate([([2, 4, 3], 0), ([2, 3], 17)], pad_id=9)
    collate.assert_called_once_with([[2, 4, 3], [2, 3]], pad_id=9)
    assert batch["input_ids"].tolist() == [[2, 4, 3], [2, 3, 9]]
    assert batch["attention_mask"].tolist() == [[True, True, True], [True, True, False]]
    assert batch["labels"].tolist() == [0, 17]
    assert batch["labels"].dtype == torch.long


@pytest.mark.parametrize("fast", [False, True])
def test_loaders_subsets_sampler_order_and_all_test_ids(training, fast):
    datasets = {
        name: FakeSplit([{"text": "hello " * (1 + i % 5), "id": str(i), "label": training.SCENARIOS[i % 18]}
                         for i in range(size)])
        for name, size in [("train", 620), ("validation", 301), ("test", 303)]
    }
    with patch.object(training, "load_dataset", return_value=datasets) as load:
        loaders = training.get_dataloaders(FakeTokenizer(), batch_size=64, max_len=5, num_workers=0, fast=fast)
    load.assert_called_once_with(training.DATASET_NAME, training.DATASET_CONFIG)
    assert [len(loader.dataset) for loader in loaders] == ([512, 256, 256] if fast else [620, 301, 303])
    assert isinstance(loaders[0].sampler, RandomSampler)
    assert loaders[0].drop_last
    for loader in loaders[1:]:
        assert isinstance(loader.sampler, SequentialSampler)
        assert not loader.drop_last
        assert sum(len(batch["labels"]) for batch in loader) == len(loader.dataset)
    expected_ids = datasets["test"].shuffle(seed=0).select(range(256))["id"] if fast else datasets["test"]["id"]
    assert loaders[2].dataset.ids == expected_ids
    batch = next(iter(loaders[2]))
    assert batch["input_ids"].size(1) <= 5
    assert batch["attention_mask"].dtype == torch.bool


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_pretrained_pooling_mask_and_parameter_budget(training, pooling):
    backbone = TinyBackbone()
    model = training.PretrainedTextClassifier(backbone, 18, pooling, dropout=0).eval()
    ids = torch.tensor([[2, 4, 3, 0], [2, 3, 0, 0]])
    mask = ids != 0
    hidden = backbone(ids, mask).last_hidden_state
    expected = hidden[:, 0] if pooling == "cls" else torch.stack([hidden[0, :3].mean(0), hidden[1, :2].mean(0)])
    torch.testing.assert_close(model(ids, mask), model.head(expected))
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in backbone.parameters()) + 8 * 18 + 18
    assert model.backbone is backbone
    with pytest.raises(ValueError):
        training.PretrainedTextClassifier(backbone, 18, "max")


@pytest.mark.parametrize("freeze", [True, False])
def test_backbone_freezing_and_parameter_print(training, freeze, capsys):
    with patch.object(training.AutoModel, "from_pretrained", return_value=TinyBackbone()) as load:
        model = training.get_pretrained_encoder(18, freeze_backbone=freeze)
    load.assert_called_once_with(training.PRETRAINED_NAME)
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == (not freeze or name.startswith("head."))
    model.train()
    assert model.backbone.training  # Заморозка параметров сохраняет dropout в train-режиме.
    printed = capsys.readouterr().out
    assert "Total parameters:" in printed and "Trainable parameters:" in printed


def make_loader(training, shuffle=True):
    rows = [([2, 4, 4, 3], 0), ([2, 5, 5, 3], 1)] * 16
    return DataLoader(rows, batch_size=8, shuffle=shuffle, collate_fn=lambda batch: training.batch_collate(batch, 0))


def test_training_reproducibility_frozen_backbone_and_scheduler(training):
    training.set_seed(3)
    original = training.PretrainedTextClassifier(TinyBackbone(), 2, dropout=.1)
    for p in original.backbone.parameters():
        p.requires_grad = False
    initial_backbone = copy.deepcopy(original.backbone.state_dict())
    model = copy.deepcopy(original)
    optimizers, schedulers = [], []
    optimizer_class, scheduler_class = training.AdamW, training.CosineAnnealingLR

    def optimizer_factory(params, **kwargs):
        params = list(params)
        assert {id(p) for p in params} == {id(p) for p in model.head.parameters()}
        assert kwargs["weight_decay"] == .01
        optimizer = optimizer_class(params, **kwargs)
        optimizers.append(optimizer)
        return optimizer

    def scheduler_factory(*args, **kwargs):
        scheduler = scheduler_class(*args, **kwargs)
        schedulers.append(scheduler)
        return scheduler

    with patch.object(training, "AdamW", side_effect=optimizer_factory), patch.object(training, "CosineAnnealingLR", side_effect=scheduler_factory):
        history = training.train(model, make_loader(training), make_loader(training, False), epochs=6, lr=.08, device="cpu", seed=42)
    assert schedulers[0].last_epoch == 6
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(0)
    assert set(history) == {"train_loss", "val_loss", "val_acc"}
    assert all(len(values) == 6 and all(type(value) is float for value in values) for values in history.values())
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["val_acc"][-1] == 1
    assert not model.training
    for name, value in initial_backbone.items():
        torch.testing.assert_close(model.backbone.state_dict()[name], value)
    repeated = copy.deepcopy(original)
    history2 = training.train(repeated, make_loader(training), make_loader(training, False), epochs=6, lr=.08, device="cpu", seed=42)
    assert history2 == history


def test_training_loss_weights_last_short_batch(training):
    class FixedLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.tensor([2., -1.]))

        def forward(self, ids, mask):
            return self.logits.expand(ids.size(0), -1)

    rows = [([2, 3], 0), ([2, 3], 0), ([2, 3], 1)]
    loader = DataLoader(rows, batch_size=2, collate_fn=lambda batch: training.batch_collate(batch, 0))
    model = FixedLogits()
    expected = nn.CrossEntropyLoss()(model.logits.expand(3, -1), torch.tensor([0, 0, 1])).item()
    history = training.train(model, loader, loader, epochs=1, lr=0, device="cpu")
    assert history["train_loss"][0] == pytest.approx(expected)
    assert history["val_loss"][0] == pytest.approx(expected)
    assert history["val_acc"][0] == pytest.approx(2 / 3)
    predictions, labels = training.collect_predictions(model, loader, "cpu")
    assert predictions.tolist() == [0, 0, 0]
    assert labels.tolist() == [0, 0, 1]


def test_csv_predictions_use_scenario_names(training, tmp_path):
    import numpy as np
    path = tmp_path / "predictions.csv"
    training.save_predictions(["01", "02"], np.array([0, 17]), np.array([1, 17]), path)
    assert path.read_text().splitlines() == ["id,label,pred", "01,alarm,audio", "02,weather,weather"]
