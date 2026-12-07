"""Метрики расстояния между распределениями для детекции дрифта.

Реализуемые метрики:
    mmd_rbf                    — квадрат MMD с RBF-ядром (задание B1.1a).
    cosine_centroid_distance   — косинусное расстояние между центроидами (задание B1.1b).
    sliced_wasserstein_distance — Sliced Wasserstein-1 (задание B1.1c).

Вспомогательные функции (уже реализованы):
    _pairwise_squared_distances — матрица квадратов евклидовых расстояний.
    _quantile_resample          — линейная интерполяция по квантильной сетке.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ======================================================================
# Вспомогательные функции (НЕ ИЗМЕНЯТЬ)
# ======================================================================

def _pairwise_squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Матрица квадратов евклидовых расстояний между строками ``a`` и ``b``.

    Использует тождество ||x − y||² = ||x||² + ||y||² − 2x·y
    и зажимает результат снизу нулём для защиты от ошибок округления.

    Args:
        a: Тензор формы ``(N, D)``.
        b: Тензор формы ``(M, D)``.

    Returns:
        Тензор формы ``(N, M)``.
    """
    a_sq = (a * a).sum(dim=1, keepdim=True)       # (N, 1)
    b_sq = (b * b).sum(dim=1, keepdim=True).T     # (1, M)
    cross = a @ b.T                                # (N, M)
    return (a_sq + b_sq - 2.0 * cross).clamp_min(0.0)


# ======================================================================
# Задание B1.1a. MMD с RBF-ядром
# ======================================================================

def _validate_pair(X, Y):
    if X.dim() != 2 or Y.dim() != 2:
        raise ValueError("X and Y must be 2D tensors")
    if X.size(1) != Y.size(1):
        raise ValueError(f"feature dims differ: {X.size(1)} vs {Y.size(1)}")
    if X.size(0) < 1 or Y.size(0) < 1:
        raise ValueError("X and Y must be non-empty")

def mmd_rbf(X, Y, gamma=None):
    _validate_pair(X, Y)

    if gamma is None:
        Z = torch.cat([X, Y], dim=0)
        d2 = _pairwise_squared_distances(Z, Z)
        triu = torch.triu(d2, diagonal=1)
        median = triu[triu > 0].median() if (triu > 0).any() else torch.tensor(0.0, device=Z.device)
        gamma = 1.0 / (2.0 * median) if median.item() > 0 else 1.0
        gamma = float(gamma)

    K_XX = torch.exp(-gamma * _pairwise_squared_distances(X, X)).mean()
    K_YY = torch.exp(-gamma * _pairwise_squared_distances(Y, Y)).mean()
    K_XY = torch.exp(-gamma * _pairwise_squared_distances(X, Y)).mean()
    return K_XX - 2.0 * K_XY + K_YY


# ======================================================================
# Задание B1.1b. Косинусное расстояние между центроидами
# ======================================================================

def cosine_centroid_distance(X, Y):
    _validate_pair(X, Y)
    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    sim = F.cosine_similarity(mu_x, mu_y, dim=0, eps=1e-12)
    return 1.0 - sim

# ======================================================================
# Задание B1.1c. Sliced Wasserstein Distance
# ======================================================================

def sliced_wasserstein_distance(X, Y, n_projections=100, seed=None):
    _validate_pair(X, Y)
    if n_projections < 1:
        raise ValueError(f"n_projections must be >= 1, got {n_projections}")

    D = X.size(1)
    device, dtype = X.device, X.dtype

    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(int(seed))
    else:
        gen = None

    theta = torch.randn(n_projections, D, device=device, dtype=dtype, generator=gen)
    theta = theta / theta.norm(dim=1, keepdim=True).clamp_min(1e-12)

    P_X = X @ theta.T   # (N, K)
    P_Y = Y @ theta.T   # (M, K)

    P_X, _ = torch.sort(P_X, dim=0)
    P_Y, _ = torch.sort(P_Y, dim=0)

    N, M = P_X.size(0), P_Y.size(0)
    if N != M:
        grid = torch.linspace(0.0, 1.0, steps=max(N, M), device=device, dtype=dtype)
        P_X = _quantile_resample(P_X, grid)
        P_Y = _quantile_resample(P_Y, grid)

    return (P_X - P_Y).abs().mean()


def _quantile_resample(
    sorted_values: torch.Tensor,
    quantile_grid: torch.Tensor,
) -> torch.Tensor:
    """Линейная интерполяция отсортированных значений на квантильной сетке.

    Используется в ``sliced_wasserstein_distance`` для выравнивания
    выборок разного размера.

    Args:
        sorted_values: Тензор ``(S, K)`` — каждый столбец отсортирован.
        quantile_grid: Тензор ``(T,)`` со значениями в ``[0, 1]``.

    Returns:
        Тензор ``(T, K)``.
    """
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

    left_values = sorted_values[left]    # (T, K)
    right_values = sorted_values[right]  # (T, K)
    return left_values + weights.unsqueeze(1) * (right_values - left_values)