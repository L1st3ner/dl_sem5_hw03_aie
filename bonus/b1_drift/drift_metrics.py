from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_samples(X: torch.Tensor, Y: torch.Tensor) -> None:
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("Both samples must be two-dimensional")
    if X.size(1) != Y.size(1):
        raise ValueError("Samples must have the same number of features")
    if X.size(0) == 0 or Y.size(0) == 0:
        raise ValueError("Both samples must contain at least one row")


def _pairwise_squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_sq = (a * a).sum(dim=1, keepdim=True)
    b_sq = (b * b).sum(dim=1, keepdim=True).T
    cross = a @ b.T
    return (a_sq + b_sq - 2.0 * cross).clamp_min(0.0)


def mmd_rbf(
    X: torch.Tensor,
    Y: torch.Tensor,
    gamma: float | None = None,
) -> torch.Tensor:
    _validate_samples(X, Y)

    if gamma is None:
        combined = torch.cat((X, Y), dim=0)
        squared_distances = _pairwise_squared_distances(combined, combined)
        rows, columns = torch.triu_indices(
            combined.size(0), combined.size(0), offset=1, device=X.device
        )
        median = squared_distances[rows, columns].median().item()
        gamma = 1.0 / (2.0 * median) if median > 0.0 else 1.0
        split = X.size(0)
        distances_xx = squared_distances[:split, :split]
        distances_xy = squared_distances[:split, split:]
        distances_yy = squared_distances[split:, split:]
    else:
        distances_xx = _pairwise_squared_distances(X, X)
        distances_xy = _pairwise_squared_distances(X, Y)
        distances_yy = _pairwise_squared_distances(Y, Y)

    kernel_xx = torch.exp(-gamma * distances_xx).mean()
    kernel_xy = torch.exp(-gamma * distances_xy).mean()
    kernel_yy = torch.exp(-gamma * distances_yy).mean()
    return (kernel_xx + kernel_yy - 2.0 * kernel_xy).clamp_min(0.0)


def cosine_centroid_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    _validate_samples(X, Y)
    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    similarity = F.cosine_similarity(mu_x, mu_y, dim=0, eps=1e-12)
    return (1.0 - similarity).clamp(0.0, 2.0)


def sliced_wasserstein_distance(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_projections: int = 100,
    seed: int | None = None,
) -> torch.Tensor:
    _validate_samples(X, Y)
    if n_projections < 1:
        raise ValueError("n_projections must be at least 1")

    generator = None
    if seed is not None:
        generator = torch.Generator(device=X.device).manual_seed(int(seed))
    directions = torch.randn(
        n_projections, X.size(1), device=X.device, dtype=X.dtype, generator=generator
    )
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
    projections_x = (X @ directions.T).sort(dim=0).values
    projections_y = (Y @ directions.T).sort(dim=0).values

    if X.size(0) != Y.size(0):
        quantile_grid = torch.linspace(
            0.0, 1.0, steps=max(X.size(0), Y.size(0)), device=X.device, dtype=X.dtype
        )
        projections_x = _quantile_resample(projections_x, quantile_grid)
        projections_y = _quantile_resample(projections_y, quantile_grid)

    return (projections_x - projections_y).abs().mean()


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
