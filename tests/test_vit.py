"""Проверки разбиения на патчи, загрузчиков EuroSAT и обучения классификатора."""

import copy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

from modules.vit import PatchEmbedding


@pytest.fixture(scope="module")
def training():
    pytest.importorskip("torchvision")
    pytest.importorskip("timm")
    from scripts import train_vit
    train_vit.tqdm = lambda loader, **kwargs: loader
    return train_vit


@pytest.mark.parametrize("batch,channels,height,width,size,dim", [
    (2, 3, 32, 48, 8, 12), (1, 1, 6, 12, 3, 5), (2, 4, 8, 8, 1, 7),
])
def test_patch_projection_matches_explicit_patches(batch, channels, height, width, size, dim):
    torch.manual_seed(13)
    model = PatchEmbedding(channels, size, dim).double()
    images = torch.randn(batch, channels, height, width, dtype=torch.float64, requires_grad=True)
    patches = images.unfold(2, size, size).unfold(3, size, size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(batch, -1, channels * size * size)
    expected = patches @ model.proj.weight.flatten(1).T + model.proj.bias
    actual = model(images)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (batch, (height // size) * (width // size), dim)
    assert (model.in_channels, model.patch_size, model.d_model) == (channels, size, dim)
    assert len([layer for layer in model.modules() if isinstance(layer, nn.Conv2d)]) == 1
    assert model.proj.kernel_size == model.proj.stride == (size, size)
    assert model.proj.padding == (0, 0)
    actual.square().sum().backward()
    assert torch.isfinite(images.grad).all()
    assert model.proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("height,width", [(15, 16), (16, 15), (15, 15)])
def test_patch_rejects_nondivisible_dimensions(height, width):
    model = PatchEmbedding(3, 8, 12)
    with pytest.raises(ValueError) as error:
        model(torch.randn(2, 3, height, width))
    message = str(error.value)
    assert str(height) in message and str(width) in message
    assert str(height % 8) in message and str(width % 8) in message


class TinyVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, 8), nn.Dropout(.1))
        self.head = nn.Linear(8, 1000)

    def forward(self, images):
        return self.head(self.backbone(images.mean(dim=(-2, -1))))


@pytest.mark.parametrize("freeze", [True, False])
def test_pretrained_model_head_freezing_and_parameter_output(training, freeze, capsys):
    with patch.object(training.timm, "create_model", return_value=TinyVisionModel()) as factory:
        model = training.get_pretrained_vit(10, freeze_backbone=freeze)
    factory.assert_called_once_with("vit_tiny_patch16_224", pretrained=True)
    assert model.head.in_features == 8 and model.head.out_features == 10
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad == (not freeze or name.startswith("head."))
    model.train()
    assert model.backbone.training
    assert model(torch.randn(2, 3, 8, 8)).shape == (2, 10)
    output = capsys.readouterr().out
    assert "Total parameters:" in output and "Trainable parameters:" in output


def test_eurosat_loaders_transforms_and_sample_coverage(training):
    datasets = {
        name: [{"image": Image.fromarray(np.full((8, 8, 3), 10 * index, dtype=np.uint8)),
                "label": index % 10} for index in range(size)]
        for name, size in [("train", 13), ("validation", 5), ("test", 7)]
    }
    with patch.object(training, "load_dataset", return_value=datasets) as load:
        train_loader, val_loader, test_loader = training.get_dataloaders(4, 16, 0)
    load.assert_called_once_with("timm/eurosat-rgb")
    assert isinstance(train_loader.sampler, RandomSampler) and train_loader.drop_last
    assert sum(len(labels) for _, labels in train_loader) == 12
    for loader in (val_loader, test_loader):
        assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last
        assert sum(len(labels) for _, labels in loader) == len(loader.dataset)
        transform = loader.dataset.transform
        assert transform.transforms[0].interpolation == training.InterpolationMode.BILINEAR
        assert [type(step).__name__ for step in transform.transforms] == ["Resize", "ToTensor", "Normalize"]
    images, labels = next(iter(test_loader))
    assert images.shape == (4, 3, 16, 16) and labels.dtype == torch.long
    expected = (10 / 255 - torch.tensor(training.IMAGENET_MEAN)) / torch.tensor(training.IMAGENET_STD)
    torch.testing.assert_close(images[1, :, 0, 0], expected)
    assert [type(step).__name__ for step in train_loader.dataset.transform.transforms] == [
        "Resize", "RandomHorizontalFlip", "RandomVerticalFlip", "ColorJitter", "ToTensor", "Normalize",
    ]


def test_training_reproducibility_freezing_and_scheduler(training):
    training.set_seed(7)
    images = torch.stack([torch.zeros(3, 4, 4), torch.ones(3, 4, 4)] * 16)
    labels = torch.tensor([0, 1] * 16)
    dataset = TensorDataset(images, labels)
    original = TinyVisionModel()
    original.head = nn.Linear(8, 2)
    for parameter in original.backbone.parameters():
        parameter.requires_grad = False
    model = copy.deepcopy(original)
    optimizer_class, scheduler_class = training.AdamW, training.CosineAnnealingLR
    schedulers = []

    def optimizer_factory(params, **kwargs):
        parameters = list(params)
        assert {id(p) for p in parameters} == {id(p) for p in model.head.parameters()}
        assert kwargs["weight_decay"] == .01
        return optimizer_class(parameters, **kwargs)

    def scheduler_factory(*args, **kwargs):
        scheduler = scheduler_class(*args, **kwargs)
        schedulers.append(scheduler)
        return scheduler

    def fit(instance):
        return training.train(instance,
            DataLoader(dataset, batch_size=8, shuffle=True),
            DataLoader(dataset, batch_size=8), epochs=8, lr=.1, device="cpu", seed=42)

    with patch.object(training, "AdamW", side_effect=optimizer_factory), patch.object(training, "CosineAnnealingLR", side_effect=scheduler_factory):
        history = fit(model)
    assert schedulers[0].last_epoch == 8
    assert set(history) == {"train_loss", "val_loss", "val_acc"}
    assert all(len(values) == 8 and all(type(value) is float for value in values) for values in history.values())
    assert history["train_loss"][-1] < history["train_loss"][0]
    assert history["val_acc"][-1] == 1
    assert not model.training
    for name, value in original.backbone.state_dict().items():
        torch.testing.assert_close(model.backbone.state_dict()[name], value)
    assert fit(copy.deepcopy(original)) == history


def test_training_loss_weights_partial_batch(training):
    class FixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.tensor([2., -1.]))

        def forward(self, images):
            return self.logits.expand(images.size(0), -1)

    dataset = TensorDataset(torch.zeros(3, 3, 4, 4), torch.tensor([0, 0, 1]))
    loader = DataLoader(dataset, batch_size=2)
    model = FixedModel()
    expected = nn.CrossEntropyLoss()(model.logits.expand(3, -1), dataset.tensors[1]).item()
    history = training.train(model, loader, loader, epochs=1, lr=0, device="cpu")
    assert history["train_loss"][0] == pytest.approx(expected)
    assert history["val_loss"][0] == pytest.approx(expected)
    assert history["val_acc"][0] == pytest.approx(2 / 3)
