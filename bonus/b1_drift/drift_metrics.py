"""Бонус B1.1: MMD² с RBF-ядром, cosine centroid distance и sliced Wasserstein-1."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_samples(X: torch.Tensor, Y: torch.Tensor) -> None:
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) < 1 or Y.size(0) < 1:
        raise ValueError(f"Expected nonempty (N, D), (M, D) samples, got {tuple(X.shape)}, {tuple(Y.shape)}")
# ======================================================================
# Вспомогательные функции расстояний и интерполяции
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

def mmd_rbf(
    X: torch.Tensor,
    Y: torch.Tensor,
    gamma: float | None = None,
) -> torch.Tensor:
    """Вычисляет MMD² как средние RBF-ядер по всем парам, включая диагональ.

    При ``gamma=None`` применяется median heuristic по строгому верхнему
    треугольнику расстояний объединённой выборки. Нулевая медиана даёт gamma=1.
    Входы: непустые ``(N, D)`` и ``(M, D)``; результат — скалярный тензор.
    Несогласованные формы вызывают ``ValueError``.
    """
    _validate_samples(X, Y)
    if gamma is None:
        combined = torch.cat((X, Y), dim=0)
        distances = _pairwise_squared_distances(combined, combined)
        rows, cols = torch.triu_indices(
            combined.size(0), combined.size(0), offset=1, device=X.device
        )
        median = distances[rows, cols].median()
        gamma = 1.0 / (2.0 * median) if median.item() > 0 else 1.0
    k_xx = torch.exp(-gamma * _pairwise_squared_distances(X, X))
    k_xy = torch.exp(-gamma * _pairwise_squared_distances(X, Y))
    k_yy = torch.exp(-gamma * _pairwise_squared_distances(Y, Y))
    return k_xx.mean() - 2.0 * k_xy.mean() + k_yy.mean()
# ======================================================================
# Задание B1.1b. Косинусное расстояние между центроидами
# ======================================================================

def cosine_centroid_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Возвращает ``1 - cos(mean(X), mean(Y))`` с eps=1e-12.

    Входы — непустые двумерные выборки с одинаковым числом признаков.
    Несогласованные формы вызывают ``ValueError``.
    """
    _validate_samples(X, Y)
    return 1.0 - F.cosine_similarity(X.mean(dim=0), Y.mean(dim=0), dim=0, eps=1e-12)
# ======================================================================
# Задание B1.1c. Sliced Wasserstein Distance
# ======================================================================

def sliced_wasserstein_distance(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_projections: int = 100,
    seed: int | None = None,
) -> torch.Tensor:
    """Оценивает Wasserstein-1 по случайным единичным направлениям.

    Проекции сортируются; разные размеры выборок выравниваются линейной
    интерполяцией на общей квантильной сетке. Результат — средняя абсолютная
    разность проекций. При заданном seed используется локальный Generator,
    сохраняющий глобальное состояние RNG. Устройства и dtype соответствуют X.
    """
    _validate_samples(X, Y)
    if n_projections < 1:
        raise ValueError(f"n_projections must be >= 1, got {n_projections}")
    generator = None
    if seed is not None:
        generator = torch.Generator(device=X.device).manual_seed(int(seed))
    directions = torch.randn(
        n_projections, X.size(1), generator=generator, device=X.device, dtype=X.dtype
    )
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
    x_sorted = (X @ directions.T).sort(dim=0).values
    y_sorted = (Y @ directions.T).sort(dim=0).values
    if X.size(0) != Y.size(0):
        grid = torch.linspace(
            0.0, 1.0, steps=max(X.size(0), Y.size(0)), device=X.device, dtype=X.dtype
        )
        x_sorted = _quantile_resample(x_sorted, grid)
        y_sorted = _quantile_resample(y_sorted, grid)
    return (x_sorted - y_sorted).abs().mean()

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
