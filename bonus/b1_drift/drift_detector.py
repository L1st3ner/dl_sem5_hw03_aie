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
        return float(self._metric_fn(a, b, **self.metric_kwargs).item())


    def fit(self, reference: torch.Tensor) -> None:
        size = self.window_size
        if reference.ndim != 2 or len(reference) < size:
            raise ValueError("Expected a matrix with at least one full window")
        if self.threshold is None:
            n = len(reference) // size
            if n < 2:
                raise ValueError("Adaptive calibration needs at least two windows")
            windows = reference[:n * size].split(size)
            distances = torch.tensor([
                self._compute_distance(windows[i], windows[j])
                for i in range(n) for j in range(i + 1, n)
            ], dtype=torch.float64)
            threshold = distances.mean() + 3 * distances.std(unbiased=False)
        else:
            threshold = self.threshold
        self._fitted_threshold = float(threshold)
        self._reference = reference.detach().clone()


    def detect(self, stream: torch.Tensor) -> dict[str, Any]:
        if self._reference is None or self._fitted_threshold is None:
            raise RuntimeError("Call fit before detect")
        if stream.ndim != 2 or stream.size(1) != self._reference.size(1):
            raise ValueError("Invalid stream shape")
        distances = []
        first = None
        for start in range(0, len(stream) - self.window_size + 1, self.step):
            window = stream[start:start + self.window_size]
            distance = self._compute_distance(window, self._reference)
            distances.append(distance)
            if first is None and distance > self._fitted_threshold:
                first = start
        return {
            "drift_detected": first is not None,
            "drift_index": first,
            "distances": distances,
            "threshold": self._fitted_threshold,
        }
