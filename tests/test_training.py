import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import train_vit


@pytest.mark.parametrize("freeze", [True, False])
def test_head(monkeypatch, freeze):
    def create_model(name, pretrained):
        assert name == "vit_tiny_patch16_224" and pretrained
        model = nn.Sequential(nn.Linear(4, 192))
        model.add_module("head", nn.Linear(192, 1000))
        return model

    monkeypatch.setattr(train_vit.timm, "create_model", create_model)
    model = train_vit.get_pretrained_vit(10, freeze)
    assert model(torch.ones(2, 4)).shape == (2, 10)
    for name, param in model.named_parameters():
        assert param.requires_grad == (not freeze or name.startswith("head."))


def test_train_frozen_backbone():
    model = nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 2))
    model[0].requires_grad_(False)
    before = [p.detach().clone() for p in model.parameters()]
    dataset = TensorDataset(torch.ones(7, 4), torch.zeros(7, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=4)
    history = train_vit.train(model, loader, loader, epochs=2, device="cpu")
    assert set(history) == {"train_loss", "val_loss", "val_acc"}
    assert all(len(values) == 2 for values in history.values())
    assert torch.equal(model[0].weight, before[0])
    assert not torch.equal(model[1].weight, before[2])
    assert history["val_loss"][1] < history["val_loss"][0]
    assert not model.training
