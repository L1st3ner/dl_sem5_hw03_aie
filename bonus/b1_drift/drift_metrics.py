from __future__ import annotations

import torch
import torch.nn.functional as F


def _pairwise_squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_sq = (a * a).sum(dim=1, keepdim=True)
    b_sq = (b * b).sum(dim=1, keepdim=True).T
    cross = a @ b.T
    return (a_sq + b_sq - 2.0 * cross).clamp_min(0.0)


def _validate_samples(X: torch.Tensor, Y: torch.Tensor) -> None:
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or not len(X) or not len(Y):
        raise ValueError("Expected nonempty matrices with equal feature dimensions")


def mmd_rbf(
    X: torch.Tensor,
    Y: torch.Tensor,
    gamma: float | None = None,
) -> torch.Tensor:
    _validate_samples(X, Y)
    if gamma is None:
        z = torch.cat((X, Y))
        rows, cols = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
        median = _pairwise_squared_distances(z, z)[rows, cols].median()
        gamma = 0.5 / median if median > 0 else 1.0

    def kernel_mean(a, b):
        return torch.exp(-gamma * _pairwise_squared_distances(a, b)).mean()

    return kernel_mean(X, X) + kernel_mean(Y, Y) - 2 * kernel_mean(X, Y)


def cosine_centroid_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    _validate_samples(X, Y)
    similarity = F.cosine_similarity(X.mean(0), Y.mean(0), dim=0, eps=1e-12)
    return (1 - similarity).clamp(0, 2)


def sliced_wasserstein_distance(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_projections: int = 100,
    seed: int | None = None,
) -> torch.Tensor:
    _validate_samples(X, Y)
    if n_projections < 1:
        raise ValueError("n_projections must be positive")
    generator = None
    if seed is not None:
        generator = torch.Generator(device=X.device).manual_seed(int(seed))
    directions = torch.randn(n_projections, X.size(1), generator=generator,
                             dtype=X.dtype, device=X.device)
    projection = F.normalize(directions, dim=1, eps=1e-12).T
    a = (X @ projection).sort(dim=0).values
    b = (Y @ projection).sort(dim=0).values
    if len(a) != len(b):
        grid = torch.linspace(0, 1, max(len(a), len(b)), device=X.device, dtype=X.dtype)
        a = _quantile_resample(a, grid)
        b = _quantile_resample(b, grid)
    return (a - b).abs().mean()


def _quantile_resample(
    sorted_values: torch.Tensor,
    quantile_grid: torch.Tensor,
) -> torch.Tensor:
    s = sorted_values.size(0)
    if s == 1:
        return sorted_values.expand(quantile_grid.size(0), -1)

    source_positions = torch.linspace(
        0.0, 1.0, steps=s, device=sorted_values.device, dtype=sorted_values.dtype
    )

    indices = torch.searchsorted(source_positions, quantile_grid)
    indices = indices.clamp(min=1, max=s - 1)

    left = indices - 1
    right = indices

    left_pos = source_positions[left]
    right_pos = source_positions[right]

    weights = (quantile_grid - left_pos) / (right_pos - left_pos)

    left_values = sorted_values[left]
    right_values = sorted_values[right]
    return left_values + weights.unsqueeze(1) * (right_values - left_values)
