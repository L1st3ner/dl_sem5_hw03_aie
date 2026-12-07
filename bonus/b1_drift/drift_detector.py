"""Детектор дрифта на основе скользящего окна.

Классы:
    DriftDetector — скользящее окно + порог для обнаружения дрифта
                    (задание B1.3).
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from bonus.b1_drift.drift_metrics import (
    cosine_centroid_distance,
    mmd_rbf,
    sliced_wasserstein_distance,
)

_METRICS: dict[str, Callable[..., torch.Tensor]] = {
    "mmd": mmd_rbf,
    "cosine": cosine_centroid_distance,
    "swd": sliced_wasserstein_distance,
}


class DriftDetector:
    """Обнаруживает дрифт распределения методом скользящего окна.

    Принцип работы:
        - ``fit`` сохраняет референсную выборку и вычисляет порог.
        - ``detect`` скользит окном по потоку, считает расстояние
          каждого окна до референса и сообщает о первом превышении
          порога.

    Args:
        metric: Метрика — ``"mmd"``, ``"cosine"`` или ``"swd"``.
        window_size: Размер скользящего окна.
        threshold: Фиксированный порог. Если ``None`` — вычисляется
            адаптивно в ``fit``.
        step: Шаг скользящего окна.
        metric_kwargs: Дополнительные аргументы для метрики
            (например, ``{"gamma": 0.1}`` для ``"mmd"``).
    """

    def __init__(
        self,
        metric: str = "mmd",
        window_size: int = 50,
        threshold: float | None = None,
        step: int = 1,
        metric_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if metric not in _METRICS:
            raise ValueError(
                f"metric must be one of {sorted(_METRICS)}, got {metric!r}"
            )
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        if threshold is not None and threshold < 0:
            raise ValueError(f"threshold must be >= 0, got {threshold}")

        self.metric = metric
        self.window_size = window_size
        self.threshold = threshold
        self.step = step
        self.metric_kwargs: dict[str, Any] = dict(metric_kwargs or {})

        self._metric_fn = _METRICS[metric]
        self._reference: torch.Tensor | None = None
        self._fitted_threshold: float | None = None

    def _compute_distance(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """Вычисляет расстояние между двумя выборками (скаляр)."""
        return float(self._metric_fn(a, b, **self.metric_kwargs).item())

    # ------------------------------------------------------------------
    # Задание B1.3a — fit
    # ------------------------------------------------------------------

    def fit(self, reference):
        if reference.dim() != 2:
            raise ValueError("reference must be 2D")
        if reference.size(0) < self.window_size:
            raise ValueError(
                f"reference has {reference.size(0)} samples, need >= window_size={self.window_size}"
            )

        self._reference = reference

        if self.threshold is not None:
            self._fitted_threshold = float(self.threshold)
            return

        n_windows = reference.size(0) // self.window_size
        if n_windows < 2:
            raise ValueError(
                f"adaptive threshold needs >= 2 * window_size={self.window_size} samples, "
                f"got {reference.size(0)}"
            )

        windows = [
            reference[i * self.window_size : (i + 1) * self.window_size]
            for i in range(n_windows)
        ]

        dists = []
        for i in range(n_windows):
            for j in range(i + 1, n_windows):
                dists.append(self._compute_distance(windows[i], windows[j]))

        d = torch.tensor(dists, dtype=torch.float64)
        mu = d.mean()
        sigma = d.std(unbiased=False) if len(dists) > 1 else torch.tensor(0.0, dtype=torch.float64)
        self._fitted_threshold = float(mu + 3.0 * sigma)

    # ------------------------------------------------------------------
    # Задание B1.3b — detect
    # ------------------------------------------------------------------

    def detect(self, stream):
        if self._reference is None or self._fitted_threshold is None:
            raise RuntimeError("DriftDetector is not fitted. Call fit() first.")
        if stream.dim() != 2:
            raise ValueError("stream must be 2D")
        if stream.size(1) != self._reference.size(1):
            raise ValueError(
                f"stream feature dim {stream.size(1)} != reference {self._reference.size(1)}"
            )

        T = stream.size(0)
        if T < self.window_size:
            return {
                "drift_detected": False,
                "drift_index": None,
                "distances": [],
                "threshold": self._fitted_threshold,
            }

        distances = []
        drift_index = None
        for start in range(0, T - self.window_size + 1, self.step):
            window = stream[start : start + self.window_size]
            d = self._compute_distance(window, self._reference)
            distances.append(d)
            if d > self._fitted_threshold and drift_index is None:
                drift_index = start

        return {
            "drift_detected": drift_index is not None,
            "drift_index": drift_index,
            "distances": distances,
            "threshold": self._fitted_threshold,
        }