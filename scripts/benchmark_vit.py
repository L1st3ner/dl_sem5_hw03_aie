from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bonus.b2_distillation._teacher_loader import load_teacher
from bonus.b2_distillation.student_vit import build_student_vit
from scripts.train_vit import NUM_CLASSES, set_seed


@torch.inference_mode()
def measure_latency(
    model: nn.Module,
    device: str,
    batch_size: int,
    warmup: int = 10,
    repeats: int = 50,
) -> dict[str, float]:
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    model = model.to(device).eval()

    for _ in range(warmup):
        model(images)

    if device == "cuda":
        torch.cuda.synchronize()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(repeats)
        ]

        for start, end in events:
            start.record()
            model(images)
            end.record()

        torch.cuda.synchronize()
        milliseconds = np.array([start.elapsed_time(end) for start, end in events])
    else:
        durations = []

        for _ in range(repeats):
            start = time.perf_counter()
            model(images)
            durations.append(1000 * (time.perf_counter() - start))

        milliseconds = np.array(durations)

    return {
        "batch_size": batch_size,
        "median_ms_per_batch": float(np.median(milliseconds)),
        "p90_ms_per_batch": float(np.percentile(milliseconds, 90)),
        "images_per_second": float(1000 * batch_size / milliseconds.mean()),
    }


def main() -> None:
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = load_teacher("results/model.pt", NUM_CLASSES, device)
    student = build_student_vit(NUM_CLASSES, num_blocks=3)
    student.load_state_dict(
        torch.load(
            "results/bonus/b2_distillation/student_model.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    results = {
        "teacher_sha256": hashlib.sha256(Path("results/model.pt").read_bytes()).hexdigest(),
        "student_sha256": hashlib.sha256(
            Path("results/bonus/b2_distillation/student_model.pt").read_bytes()
        ).hexdigest(),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "torch": torch.__version__,
        "precision": "float32",
        "input_shape": [3, 224, 224],
        "warmup": 10,
        "repeats": 50,
        "scope": "Model forward with input tensors on device",
        "models": {},
    }

    for name, model in [("teacher", teacher), ("student", student)]:
        results["models"][name] = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "latency": [measure_latency(model, device, batch_size) for batch_size in [1, 64]],
        }

    Path("results/benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
