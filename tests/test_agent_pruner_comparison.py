import json

import numpy as np
import pytest

from eneuro.agent import SearchSpace, TrialResult
from eneuro.agent.car_executor import CarBehavioralCloningExecutor, TinySteeringRegressor, _SearchDeadline
from eneuro.agent.donkeycar_executor import DonkeyCarSteeringExecutor
from eneuro.agent.timed_search import run_timed_search
from eneuro.nn import resnet18_regression


def _vehicle_executor(dataset, data_dir, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    image_dir = data_dir
    if dataset == "car":
        image_dir = data_dir / "IMG"
        image_dir.mkdir()
    rows = ["center,steering"]
    for sample in range(12):
        steering = sample / 20.0 - 0.3
        filename = f"{sample}_{steering:.3f}.jpg"
        ok, encoded = cv2.imencode(".jpg", np.full((8, 8, 3), 20 + sample, dtype=np.uint8))
        assert ok
        (image_dir / filename).write_bytes(encoded.tobytes())
        rows.append(f"IMG/{filename},{steering}")
    if dataset == "car":
        (data_dir / "driving_log.csv").write_text("\n".join(rows), encoding="utf-8")
        return CarBehavioralCloningExecutor(data_dir, epochs=4, device="cpu", image_size=(8, 8))

    # Exercise DonkeyCar’s data layout and the real vehicle loop with a small CPU model.
    monkeypatch.setattr(resnet18_regression, "ResNet18Regressor", lambda out_features: TinySteeringRegressor())
    return DonkeyCarSteeringExecutor(data_dir, epochs=4, device="cpu", image_size=(8, 8))


@pytest.mark.parametrize("dataset", ["car", "donkeycar"])
def test_vehicle_validation_reports_each_epoch_and_pruning_stops_training(dataset, tmp_path, monkeypatch):
    executor = _vehicle_executor(dataset, tmp_path, monkeypatch)
    config = {"lr": 0.001, "batch_size": 4, "optimizer": "sgd"}
    baseline = executor.execute(config)
    full_curve = []

    def record(epoch, objective):
        full_curve.append((epoch, objective))
        return epoch == executor.epochs

    completed = executor.execute_with_progress(config, record)
    assert completed.status == baseline.status == "completed"
    assert [epoch for epoch, _ in full_curve] == [1, 2, 3, 4]
    assert completed.objective == pytest.approx(baseline.objective)
    assert full_curve[-1][1] == pytest.approx(completed.metrics["val_mse"])
    assert completed.metrics["epochs_completed"] == 4

    pruned_curve = []

    def prune(epoch, objective):
        pruned_curve.append((epoch, objective))
        return epoch == 2

    pruned = executor.execute_with_progress(config, prune)
    assert pruned.status == "pruned"
    assert pruned.to_dict()["objective"] is None
    assert pruned.metrics["epochs_completed"] == 2
    assert pruned_curve == full_curve[:2]


def test_vehicle_counts_finished_training_when_validation_times_out(tmp_path, monkeypatch):
    executor = _vehicle_executor("car", tmp_path, monkeypatch)
    config = {"lr": 0.001, "batch_size": 4, "optimizer": "sgd"}
    evaluate = executor._evaluate
    validated_epochs = []

    def cancel_second_validation(*args, **kwargs):
        if validated_epochs:
            raise _SearchDeadline("validation timed out")
        return evaluate(*args, **kwargs)

    def record(epoch, objective):
        validated_epochs.append(epoch)
        return False

    monkeypatch.setattr(executor, "_evaluate", cancel_second_validation)
    result = executor.execute_with_progress(config, record)
    assert result.status == "timed_out"
    assert result.metrics["epochs_completed"] == 2
    assert validated_epochs == [1]


def test_timed_comparison_records_the_same_validation_schedule_and_totals(tmp_path):
    class Executor:
        epochs = 4
        scores = (0.5, 0.5, 0.5, 0.5, 0.5, 0.8, 0.25)

        def __init__(self):
            self.configs = []

        def execute(self, config, *, deadline, on_epoch):
            pytest.fail("The comparison baseline should also report validation every epoch")

        def execute_with_progress(self, config, report_progress, *, deadline, on_epoch):
            score = self.scores[len(self.configs)]
            self.configs.append(config)
            for epoch in range(1, self.epochs + 1):
                on_epoch(epoch, score, score)
                if report_progress(epoch, score):
                    return TrialResult(float("inf"), {"epochs_completed": epoch}, status="pruned")
            return TrialResult(score, {"epochs_completed": self.epochs})

        def evaluate_final(self, config, *, on_epoch, checkpoint):
            assert config == self.configs[-1]
            for epoch in (1, 2):
                on_epoch(epoch, 0.2, None)
            return {"test_mse": 0.2, "epochs_completed": 2}

    configurations = []
    for mode, expected_search_epochs, expected_sixth_epochs in (("none", 28, 4), ("median", 27, 3)):
        executor = Executor()
        output = tmp_path / mode
        status = run_timed_search(
            executor, SearchSpace(), budget_s=15, trials=7, seed=12, output=output,
            protocol={"task": "comparison"}, plot_ylabel="Objective",
            format_validation=str, format_epoch_validation=str, format_test=str,
            pruner=mode, record_progress=True,
        )
        assert status == 0
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        configurations.append([trial["config"] for trial in report["trials"]])
        trial = report["trials"][5]["result"]
        assert trial["status"] == ("pruned" if mode == "median" else "completed")
        assert len(trial["intermediate_values"]) == expected_sixth_epochs
        assert report["search"]["completed_epochs"] == expected_search_epochs
        refit = report["outer_test"]
        assert refit["epochs_completed"] == 2
        assert report["total"]["completed_epochs"] == expected_search_epochs + 2
        assert report["total"]["elapsed_s"] == pytest.approx(report["search"]["elapsed_s"] + refit["elapsed_s"])
    assert configurations[0] == configurations[1]
