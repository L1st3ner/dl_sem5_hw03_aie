import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from bonus.b4_multitask._ndvi import compute_pseudo_ndvi
from bonus.b4_multitask.multitask_dataset import EuroSATMultiTaskDataset
from bonus.b4_multitask.multitask_loss import MultiTaskLoss
from bonus.b4_multitask.multitask_model import MultiTaskViT
from bonus.b4_multitask.train_multitask import train_multitask


def _pil(rgb, size=(8, 8)):
    pixels = torch.tensor(rgb, dtype=torch.uint8).view(1, 1, 3).expand(size[1], size[0], 3)
    return Image.fromarray(pixels.numpy(), mode="RGB")


def test_dataset_uses_raw_rgb_for_ndvi_before_normalizing_model_input():
    image = _pil((20, 180, 90))
    source = [{"image": image, "label": 4}]
    normalize = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.25,) * 3)]
    )
    item = EuroSATMultiTaskDataset(source, [0], transform=normalize)[0]

    assert set(item) == {"image", "cls_target", "reg_target"}
    assert item["image"].shape == (3, 8, 8)
    assert item["image"].dtype == torch.float32
    assert item["image"][0, 0, 0].item() == pytest.approx((20 / 255 - 0.5) / 0.25)
    assert item["cls_target"].shape == torch.Size([])
    assert item["cls_target"].dtype == torch.long
    assert item["cls_target"].item() == 4
    assert item["reg_target"].shape == torch.Size([])
    assert item["reg_target"].dtype == torch.float32
    assert item["reg_target"].item() == pytest.approx(
        compute_pseudo_ndvi(transforms.ToTensor()(image)), abs=1e-6
    )
    assert -1 <= item["reg_target"].item() <= 1


def test_dataset_len_and_untransformed_items_are_deterministic():
    source = [{"image": _pil((20 + i, 100, 30)), "label": i} for i in range(3)]
    dataset = EuroSATMultiTaskDataset(source, [2, 0])

    assert len(dataset) == 2
    first = dataset[0]
    again = dataset[0]
    assert first["image"].shape == (3, 8, 8)
    assert first["image"].dtype == torch.float32
    assert first["cls_target"].item() == 2
    assert first["reg_target"].item() == pytest.approx(again["reg_target"].item())


def test_multitask_model_returns_two_heads_and_backpropagates_through_backbone():
    backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 6), nn.Tanh())
    model = MultiTaskViT(backbone, d_model=6, num_classes=3)
    x = torch.rand(4, 3, 4, 4)
    out = model(x)

    assert set(out) == {"cls_logits", "reg_pred"}
    assert out["cls_logits"].shape == (4, 3)
    assert out["reg_pred"].shape == (4, 1)
    assert torch.isfinite(out["cls_logits"]).all()
    assert torch.isfinite(out["reg_pred"]).all()
    (out["cls_logits"].sum() + out["reg_pred"].sum()).backward()
    assert model.backbone[1].weight.grad is not None
    assert model.backbone[1].weight.grad.abs().sum().item() > 0


@pytest.mark.parametrize("d_model,num_classes", [(0, 2), (-1, 2), (3, 0)])
def test_multitask_model_rejects_nonpositive_dimensions(d_model, num_classes):
    with pytest.raises(ValueError):
        MultiTaskViT(nn.Identity(), d_model=d_model, num_classes=num_classes)


def test_multitask_loss_matches_weighted_reference_over_alpha_grid_and_endpoints():
    torch.manual_seed(7)
    logits = torch.randn(8, 5)
    reg_pred = torch.randn(8, 1)
    cls_target = torch.randint(0, 5, (8,))
    reg_target = torch.randn(8)
    ce = F.cross_entropy(logits, cls_target)
    mse = F.mse_loss(reg_pred.squeeze(-1), reg_target)

    for alpha in (0.0, 0.2, 0.5, 0.8, 1.0):
        loss = MultiTaskLoss(alpha)(logits, reg_pred, cls_target, reg_target)
        assert loss.shape == torch.Size([])
        assert loss.item() == pytest.approx((alpha * ce + (1 - alpha) * mse).item())
    assert MultiTaskLoss(0)(logits, reg_pred, cls_target, reg_target).item() == pytest.approx(mse.item())
    assert MultiTaskLoss(1)(logits, reg_pred, cls_target, reg_target).item() == pytest.approx(ce.item())


@pytest.mark.parametrize("alpha", [-0.01, 1.01])
def test_multitask_loss_rejects_alpha_outside_unit_interval(alpha):
    with pytest.raises(ValueError):
        MultiTaskLoss(alpha)


class _DictDataset(Dataset):
    def __init__(self):
        self.images = torch.rand(12, 3, 4, 4)
        self.cls = torch.arange(12) % 3
        self.reg = torch.linspace(-0.5, 0.5, 12)

    def __len__(self):
        return len(self.cls)

    def __getitem__(self, index):
        return {"image": self.images[index], "cls_target": self.cls[index], "reg_target": self.reg[index]}


def test_train_multitask_returns_finite_epoch_history():
    torch.manual_seed(3)
    loader = DataLoader(_DictDataset(), batch_size=4, shuffle=False)
    model = MultiTaskViT(nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 8), nn.ReLU()), 8, 3)

    history = train_multitask(model, loader, loader, epochs=2, lr=1e-2, alpha=0.4)

    assert set(history) == {"train_loss", "val_cls_acc", "val_reg_mse"}
    assert all(len(values) == 2 for values in history.values())
    assert all(math.isfinite(value) for values in history.values() for value in values)


@pytest.mark.parametrize("epochs,lr", [(0, 1e-3), (-1, 1e-3), (1, 0), (1, -0.1)])
def test_train_multitask_rejects_invalid_epoch_count_or_learning_rate(epochs, lr):
    with pytest.raises(ValueError):
        train_multitask(nn.Linear(1, 1), [], [], epochs=epochs, lr=lr)
