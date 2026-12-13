from __future__ import annotations

from itertools import combinations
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
        if reference.ndim != 2 or reference.size(0) < self.window_size:
            raise ValueError("Reference must be 2D with at least window_size rows")

        if self.threshold is not None:
            fitted_threshold = float(self.threshold)
        else:
            n_windows = reference.size(0) // self.window_size
            if n_windows < 2:
                raise ValueError("An adaptive threshold requires at least two complete windows")

            usable = reference.detach()[:n_windows * self.window_size]
            windows = usable.split(self.window_size)
            distances = torch.tensor(
                [self._compute_distance(a, b) for a, b in combinations(windows, 2)],
                dtype=torch.float64,
            )
            fitted_threshold = (distances.mean() + 3.0 * distances.std(unbiased=False)).item()

        self._reference = reference.detach().clone()
        self._fitted_threshold = fitted_threshold

    def detect(self, stream: torch.Tensor) -> dict[str, Any]:
        reference = self._reference
        threshold = self._fitted_threshold
        if reference is None or threshold is None:
            raise RuntimeError("Call fit before detecting drift")
        if stream.ndim != 2 or stream.size(1) != reference.size(1):
            raise ValueError("Stream must be 2D and match the reference feature dimension")

        distances = []
        drift_index = None
        stream = stream.detach()
        for start in range(0, stream.size(0) - self.window_size + 1, self.step):
            window = stream[start:start + self.window_size]
            distance = self._compute_distance(window, reference)
            distances.append(distance)
            if drift_index is None and distance > threshold:
                drift_index = start

        return {
            "drift_detected": drift_index is not None,
            "drift_index": drift_index,
            "distances": distances,
            "threshold": threshold,
        }
