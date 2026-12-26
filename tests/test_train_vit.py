from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from scripts import train_vit


class _FakeTimmModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Linear(2, 4)
        self.head = nn.Linear(4, 1000)


def test_get_pretrained_vit_replaces_head_and_freezes_backbone(monkeypatch, capsys):
    calls = []

    def create_model(name, pretrained):
        calls.append((name, pretrained))
        return _FakeTimmModel()

    monkeypatch.setattr(train_vit.timm, "create_model", create_model)

    model = train_vit.get_pretrained_vit(num_classes=7, freeze_backbone=True)

    assert calls == [("vit_tiny_patch16_224", True)]
    assert isinstance(model.head, nn.Linear)
    assert model.head.in_features == 4
    assert model.head.out_features == 7
    assert not model.patch_embed.weight.requires_grad
    assert model.head.weight.requires_grad
    output = capsys.readouterr().out
    assert "Total parameters:" in output
    assert "Trainable parameters:" in output


def test_get_pretrained_vit_can_leave_backbone_trainable(monkeypatch):
    monkeypatch.setattr(
        train_vit.timm,
        "create_model",
        lambda *args, **kwargs: _FakeTimmModel(),
    )

    model = train_vit.get_pretrained_vit(num_classes=3, freeze_backbone=False)

    assert all(parameter.requires_grad for parameter in model.parameters())


def test_get_dataloaders_builds_expected_splits_and_transforms(monkeypatch):
    image = Image.fromarray(np.full((16, 16, 3), 127, dtype=np.uint8))
    splits = {
        name: [{"image": image, "label": index % 2} for index in range(size)]
        for name, size in (("train", 5), ("validation", 3), ("test", 4))
    }
    calls = []

    def load_dataset(name):
        calls.append(name)
        return splits

    monkeypatch.setattr(train_vit, "load_dataset", load_dataset)

    train_loader, val_loader, test_loader = train_vit.get_dataloaders(
        batch_size=2, img_size=16, num_workers=0
    )

    assert calls == ["timm/eurosat-rgb"]
    assert len(train_loader.dataset) == 5
    assert len(val_loader.dataset) == 3
    assert len(test_loader.dataset) == 4
    assert train_loader.drop_last is True
    assert train_loader.sampler.__class__.__name__ == "RandomSampler"
    assert val_loader.sampler.__class__.__name__ == "SequentialSampler"
    assert test_loader.sampler.__class__.__name__ == "SequentialSampler"
    x, y = next(iter(test_loader))
    assert x.shape == (2, 3, 16, 16)
    assert y.dtype == torch.long
    assert torch.isfinite(x).all()
    eval_transform = test_loader.dataset.transform
    assert eval_transform.transforms[0].interpolation == train_vit.InterpolationMode.BILINEAR


def test_train_updates_only_trainable_parameters_and_returns_history():
    class TinyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(2, 4)
            self.head = nn.Linear(4, 2)
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        def forward(self, x):
            return self.head(self.backbone(x))

    model = TinyClassifier()
    frozen_before = [parameter.detach().clone() for parameter in model.backbone.parameters()]
    head_before = model.head.weight.detach().clone()
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
    y = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    history = train_vit.train(
        model, loader, loader, epochs=2, lr=0.05, device="cpu", seed=19
    )

    assert set(history) == {"train_loss", "val_loss", "val_acc"}
    assert all(len(values) == 2 for values in history.values())
    assert all(np.isfinite(value) for values in history.values() for value in values)
    assert not torch.equal(model.head.weight, head_before)
    for before, after in zip(frozen_before, model.backbone.parameters()):
        assert torch.equal(before, after)
