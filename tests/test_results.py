"""Проверка валидатора артефактов на синтетических файлах во временных каталогах."""

import csv
import json

import pytest

from scripts.check_nlp_results import EXPECTED_CONFIG, validate_run


@pytest.fixture
def artifacts(tmp_path):
    metrics = {
        "train_loss": [1.] * 10, "val_loss": [1.] * 10, "val_acc": [.9] * 10,
        "test_acc": 1., "test_loss": .1, "training_time_sec": 1.,
        "num_trainable_params": 6000, "total_params": 6000,
        "config": {**EXPECTED_CONFIG, "model": "scratch", "freeze_backbone": False, "lr": 1e-3},
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    for name in ("loss_curve.png", "confusion_matrix.png"):
        (tmp_path / name).write_bytes(b"\x89PNG\r\n\x1a\n")
    with (tmp_path / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "label", "pred"])
        writer.writerows((str(i), "calendar", "calendar") for i in range(2974))
    return tmp_path, metrics


def test_artifacts_match_actual_test_id_and_label(artifacts):
    directory, _ = artifacts
    actual_test = {str(i): {"label": "calendar"} for i in range(2974)}
    metrics, rows = validate_run(directory, "scratch", actual_test)
    assert metrics["test_acc"] == 1 and len(rows) == 2974
    actual_test["0"]["label"] = "alarm"
    with pytest.raises(ValueError, match="ground-truth"):
        validate_run(directory, "scratch", actual_test)


@pytest.mark.parametrize("change,match", [
    ({"test_acc": .9}, "does not match"),
    ({"train_loss": [1.]}, "length"),
    ({"val_acc": [float("nan")] * 10}, "invalid"),
    ({"config": {**EXPECTED_CONFIG, "fast": True}}, "fast"),
])
def test_reject_invalid_artifacts(artifacts, change, match):
    directory, metrics = artifacts
    metrics.update(change)
    (directory / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match=match):
        validate_run(directory, "scratch")


def test_reject_missing_predictions_and_smoke_test_size(artifacts):
    directory, _ = artifacts
    path = directory / "predictions.csv"
    path.write_text("id,label,pred\n0,calendar,calendar\n")
    with pytest.raises(ValueError, match="2,974"):
        validate_run(directory, "scratch")
    path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        validate_run(directory, "scratch")
