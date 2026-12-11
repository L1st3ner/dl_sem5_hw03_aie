"""Бонус B1.3: детектор дрифта эмбеддингов со скользящим окном."""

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
    """Сравнивает окна потока со всей референсной выборкой.

    Поддерживаются MMD, cosine и SWD. Порог задаётся явно либо оценивается
    по попарным расстояниям непересекающихся окон референса.
    ``metric_kwargs`` передаёт дополнительные параметры выбранной метрике.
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

    def fit(self, reference: torch.Tensor) -> None:
        """Сохраняет референс и фиксированный либо адаптивный порог.

        Адаптивный порог равен mean + 3 * std(unbiased=False) расстояний
        между всеми парами полных окон; неполный хвост отбрасывается.
        Требуется минимум одно окно для фиксированного порога и два —
        для адаптивного. Некорректная форма или размер вызывают ``ValueError``.
        """
        if reference.ndim != 2 or reference.size(0) < self.window_size:
            raise ValueError(
                f"reference must be (N, D) with N >= {self.window_size}, got {tuple(reference.shape)}"
            )
        if self.threshold is not None:
            threshold = float(self.threshold)
        else:
            n_windows = reference.size(0) // self.window_size
            if n_windows < 2:
                raise ValueError("Adaptive threshold requires at least two reference windows")
            windows = reference[:n_windows * self.window_size].reshape(n_windows, self.window_size, -1)
            distances = torch.tensor([
                self._compute_distance(windows[i], windows[j])
                for i in range(n_windows) for j in range(i + 1, n_windows)
            ], dtype=reference.dtype, device=reference.device)
            threshold = float((distances.mean() + 3.0 * distances.std(unbiased=False)).item())
        self._reference = reference
        self._fitted_threshold = threshold

    # ------------------------------------------------------------------
    # Задание B1.3b — detect
    # ------------------------------------------------------------------
    def detect(self, stream: torch.Tensor) -> dict[str, Any]:
        """Возвращает первое превышение порога и расстояния всех полных окон.

        Окна начинаются с 0 и сдвигаются на ``step``. Превышение строгое:
        ``distance > threshold``. При коротком потоке список расстояний пуст.
        Ключи результата: ``drift_detected``, ``drift_index``, ``distances``,
        ``threshold``. До fit возникает ``RuntimeError``; неверная форма
        или размерность признаков вызывают ``ValueError``.
        """
        if self._reference is None or self._fitted_threshold is None:
            raise RuntimeError("Detector is not fitted. Call fit() first.")
        if stream.ndim != 2 or stream.size(1) != self._reference.size(1):
            raise ValueError(
                f"stream must be (T, {self._reference.size(1)}), got {tuple(stream.shape)}"
            )
        distances = []
        drift_index = None
        for start in range(0, stream.size(0) - self.window_size + 1, self.step):
            distance = self._compute_distance(stream[start:start + self.window_size], self._reference)
            distances.append(distance)
            if distance > self._fitted_threshold and drift_index is None:
                drift_index = start
        return {
            "drift_detected": drift_index is not None,
            "drift_index": drift_index,
            "distances": distances,
            "threshold": self._fitted_threshold,
        }
