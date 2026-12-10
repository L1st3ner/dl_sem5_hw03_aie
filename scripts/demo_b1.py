"""Demonstrate the official B1 detector on independent synthetic windows."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from bonus.b1_drift import DriftDetector, SyntheticDriftStream


def main():
    torch.set_num_threads(1)
    output = Path(__file__).resolve().parents[1] / "results/bonus/b1_drift"
    output.mkdir(parents=True, exist_ok=True)
    generator = SyntheticDriftStream(d=16, n_components=3, seed=42)
    scenarios = ["stationary", "mean_shift", "variance_change", "component_swap"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    metrics, records = {}, []
    for axis, scenario in zip(axes.flat, scenarios):
        if scenario == "stationary":
            data, _ = generator.generate(n_before=1800, n_after=0)
            drift_point = None
        else:
            data, original_point = generator.generate(
                n_before=1200, n_after=600, drift_type=scenario,
                drift_intensity=8.0 if scenario == "mean_shift" else 3.0,
            )
            drift_point = original_point - 600
        # Reference and monitored stream are disjoint parts of one generated sample.
        reference, stream = data[:600], data[600:]
        detector = DriftDetector(metric="mmd", window_size=100, step=25)
        detector.fit(reference)
        result = detector.detect(stream)
        starts = list(range(0, len(stream) - 100 + 1, 25))
        metrics[scenario] = {**result, "true_drift_point": drift_point}
        for start, distance in zip(starts, result["distances"]):
            records.append({"scenario": scenario, "window_start": start,
                            "window_end": start + 100, "distance": distance,
                            "threshold": result["threshold"]})
        axis.plot(starts, result["distances"], label="MMD²")
        axis.axhline(result["threshold"], color="red", linestyle="--", label="reference threshold")
        if drift_point is not None:
            axis.axvline(drift_point, color="black", linestyle=":", label="true change point")
        axis.set_title(scenario)
        axis.set_xlabel("Window start in monitored stream")
        axis.set_ylabel("Distance")
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    fig.suptitle("B1: synthetic drift monitoring; window=100, step=25, seed=42")
    fig.tight_layout()
    fig.savefig(output / "drift_demo.png", dpi=150)
    plt.close(fig)
    result = {"seed": 42, "reference_size": 600, "stream_size": 1200,
              "window_size": 100, "step": 25, "dimension": 16, "scenarios": metrics}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "distances.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = ["# B1. Embedding Drift Detection", "", "Реализован официальный вариант `bonus/b1_drift/`:",
             "MMD² с median heuristic, расстояние центроидов, sliced Wasserstein, извлечение эмбеддингов и оконный детектор.",
             "Код соответствует `docs/bonus/b1_drift.md`; синтетический генератор сохранён без изменений.", "",
             "## Контрольный эксперимент", "", "Референс — 600 синтетических векторов, поток — следующие 1 200, размерность 16, seed 42.",
             "Окно 100, шаг 25. MMD² использует median heuristic. Адаптивный порог рассчитан по 15 парам шести непересекающихся окон референса: mean + 3·std (unbiased=False).",
             "Референс и поток не пересекаются; после начала наблюдения референс и порог фиксированы.", "",
             "| Сценарий | Истинная точка сдвига | Первый сигнал (начало окна) | Порог |",
             "|---|---:|---:|---:|"]
    for name in scenarios:
        r = metrics[name]
        lines.append(f"| {name} | {r['true_drift_point']} | {r['drift_index']} | {r['threshold']:.6f} |")
    lines += ["", "Индекс сигнала обозначает начало окна, которое уже просмотрено целиком: сигнал доступен после его конца (индекс + 100).",
              "Окно может пересечь границу изменения, поэтому его начало иногда меньше истинной точки сдвига.",
              "Это один воспроизводимый синтетический эксперимент, а не оценка частоты ложных тревог или доказательство падения качества NLP-модели.",
              "Официальный B1 не требует обучения или артефактов; эти графики добавлены для демонстрации поведения реализованного детектора.",
              "", "![Детекция синтетических сдвигов](drift_demo.png)", "", "Воспроизведение: `python -m scripts.demo_b1`."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("B1 demo complete")
    for name in scenarios:
        print(name, "true change", metrics[name]["true_drift_point"], "first window", metrics[name]["drift_index"])


if __name__ == "__main__":
    main()
