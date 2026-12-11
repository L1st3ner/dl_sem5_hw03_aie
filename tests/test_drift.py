"""Численные свойства метрик и состояния детектора B1."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from bonus.b1_drift.drift_detector import DriftDetector
from bonus.b1_drift.drift_metrics import (
    cosine_centroid_distance, mmd_rbf, sliced_wasserstein_distance,
)
from bonus.b1_drift.embeddings_extractor import extract_embeddings
from modules.transformer import TransformerEncoder


@pytest.mark.parametrize("gamma", [None, .3])
def test_mmd_matches_pairwise_reference(gamma):
    torch.manual_seed(8)
    x, y = torch.randn(5, 3).double(), torch.randn(7, 3).double()
    bandwidth = gamma
    if bandwidth is None:
        z = torch.cat((x, y))
        distances = torch.tensor([((z[i] - z[j]) ** 2).sum() for i in range(len(z)) for j in range(i + 1, len(z))])
        bandwidth = 1 / (2 * distances.median())
    kernel = lambda a, b: torch.exp(-bandwidth * ((a[:, None] - b[None, :]) ** 2).sum(-1)).mean()
    expected = kernel(x, x) + kernel(y, y) - 2 * kernel(x, y)
    torch.testing.assert_close(mmd_rbf(x, y, gamma), expected)
    torch.testing.assert_close(mmd_rbf(x, y, gamma), mmd_rbf(y, x, gamma))
    torch.testing.assert_close(mmd_rbf(x, x, gamma), x.new_zeros(()), atol=1e-12, rtol=0)
    assert mmd_rbf(torch.ones(1, 2), torch.ones(3, 2)).item() == 0


def test_cosine_centroids_and_zero_vectors():
    x, y = torch.randn(5, 4), torch.randn(3, 4)
    expected = 1 - F.cosine_similarity(x.mean(0), y.mean(0), dim=0, eps=1e-12)
    torch.testing.assert_close(cosine_centroid_distance(x, y), expected)
    assert torch.isfinite(cosine_centroid_distance(torch.zeros(2, 4), y))


def test_swd_quantiles_seed_and_global_rng():
    x = torch.tensor([[0.], [2.]], dtype=torch.float64)
    y = torch.tensor([[0.], [1.], [3.]], dtype=torch.float64)
    state = torch.random.get_rng_state().clone()
    actual = sliced_wasserstein_distance(x, y, seed=17)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(actual, torch.tensor(1 / 3, dtype=torch.float64))
    torch.testing.assert_close(actual, sliced_wasserstein_distance(y, x, seed=17))
    assert sliced_wasserstein_distance(x, x, seed=17).item() == 0
    assert sliced_wasserstein_distance(x[:1], y, seed=17).item() == pytest.approx(4 / 3)
    with pytest.raises(ValueError):
        sliced_wasserstein_distance(x, y, n_projections=0)


@pytest.mark.parametrize("metric", [mmd_rbf, cosine_centroid_distance, sliced_wasserstein_distance])
@pytest.mark.parametrize("x,y", [(torch.zeros(3), torch.zeros(3, 2)), (torch.zeros(0, 2), torch.zeros(3, 2)), (torch.zeros(2, 2), torch.zeros(3, 3))])
def test_metric_validation(metric, x, y):
    with pytest.raises(ValueError):
        metric(x, y)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_extraction_restores_mode_and_padding(training, pooling):
    model = TransformerEncoder(30, 8, 2, 16, 1, 10, dropout=.3)
    model.train(training)
    ids = torch.tensor([[2, 4, 3], [2, 5, 3]])
    output = extract_embeddings(model, ids, ids != 0, pooling)
    assert model.training == training
    assert not output.requires_grad
    padded = F.pad(ids, (0, 2))
    torch.testing.assert_close(output, extract_embeddings(model, padded, padded != 0, pooling))
    assert extract_embeddings(model, torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)).abs().sum() == 0


def test_extraction_restores_mode_on_exception():
    class BrokenEncoder(nn.Module):
        def forward(self, *args):
            assert not self.training and not torch.is_grad_enabled()
            raise RuntimeError("deliberate forward failure")
    model = BrokenEncoder().train()
    with pytest.raises(RuntimeError, match="deliberate"):
        extract_embeddings(model, torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool))
    assert model.training
    with pytest.raises(ValueError):
        extract_embeddings(model, torch.ones(1, 2), torch.ones(1, 2, dtype=torch.bool), "max")


def test_detector_adaptive_threshold_and_complete_distances():
    reference = torch.tensor([[0.], [0.], [1.], [1.], [3.], [3.], [999.]])
    detector = DriftDetector("swd", window_size=2, step=2, metric_kwargs={"seed": 5})
    detector.fit(reference)
    expected_distances = torch.tensor([1., 3., 2.])
    assert detector._fitted_threshold == pytest.approx((expected_distances.mean() + 3 * expected_distances.std(unbiased=False)).item())
    detector = DriftDetector("swd", window_size=2, threshold=1., step=2, metric_kwargs={"seed": 5})
    detector.fit(torch.zeros(4, 1))
    result = detector.detect(torch.tensor([[0.], [0.], [1.], [1.], [5.], [5.], [8.], [8.]]))
    assert result == {"drift_detected": True, "drift_index": 4, "distances": [0., 1., 5., 8.], "threshold": 1.}
    assert detector.detect(torch.ones(1, 1))["distances"] == []
    assert not detector.detect(torch.ones(2, 1))["drift_detected"]


def test_detector_validation_and_two_windows():
    detector = DriftDetector(window_size=3)
    with pytest.raises(RuntimeError):
        detector.detect(torch.zeros(3, 2))
    for reference in (torch.zeros(2, 2), torch.zeros(5, 2), torch.zeros(6)):
        with pytest.raises(ValueError):
            detector.fit(reference)
    detector.fit(torch.zeros(6, 2))
    assert detector._fitted_threshold == 0
    with pytest.raises(ValueError):
        detector.detect(torch.zeros(4, 3))
    for kwargs in ({"metric": "bad"}, {"window_size": 0}, {"step": 0}, {"threshold": -1}):
        with pytest.raises(ValueError):
            DriftDetector(**kwargs)
