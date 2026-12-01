import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, "code")

from eneuro.agent import MedianPruner, SearchSpace, TrialResult, create_search
import eneuro.agent.timed_search as timed_search
from eneuro.agent.timed_search import run_timed_search


class CurveExecutor:
    """Replay validation curves and record the epochs the search actually starts."""

    epochs = 4

    def __init__(self, curves):
        self.curves = iter(curves)
        self.started_epochs = []
        self.refit_configs = []

    def execute_with_progress(self, config, report_progress, *, deadline=None, on_epoch=None):
        curve, status = next(self.curves)
        started = []
        self.started_epochs.append(started)
        for epoch, objective in enumerate(curve, start=1):
            started.append(epoch)
            if on_epoch is not None:
                on_epoch(epoch, objective, objective)
            if report_progress(epoch, objective):
                return TrialResult(float("inf"), status="pruned")
        if status != "completed":
            return TrialResult(float("inf"), status=status, error="scripted failure")
        return TrialResult(curve[-1])

    def evaluate_final(self, config, *, on_epoch, checkpoint):
        self.refit_configs.append(config)
        return {"test_score": 0.2}


def _completed_references():
    return [((0.05, 0.05, epoch_three, 0.1), "completed")
            for epoch_three in (0.2, 0.3, 0.4, 0.5, 0.6)]


def _read_strict_json(text):
    def reject_nonfinite(token):
        raise AssertionError(f"non-finite JSON token: {token}")

    return json.loads(text, parse_constant=reject_nonfinite)


def test_median_prunes_at_epoch_boundary_using_only_completed_same_epoch_references():
    executor = CurveExecutor([
        ((0.9, 0.9, 0.9), "failed"),
        *_completed_references(),
        ((0.8, 0.8, 0.65, 0.0), "completed"),
        # The historical best ties the epoch 3 median. Even the poor final value must complete.
        ((0.9, 0.4, 0.9, 0.91), "completed"),
        # This would survive if the earlier pruned or failed epoch 3 value entered the median.
        ((0.9, 0.47, 0.9, 0.0), "completed"),
    ])
    result = create_search("random", executor, n_trials=9, seed=13, pruner="median").run()

    records = [trial["result"] for trial in result.trials]
    assert [record["status"] for record in records] == (
        ["failed"] + ["completed"] * 5 + ["pruned", "completed", "pruned"]
    )
    first_pruned = records[6]
    assert executor.started_epochs[6:] == [[1, 2, 3], [1, 2, 3, 4], [1, 2, 3]]
    assert first_pruned["objective"] is None
    assert first_pruned["intermediate_values"] == {"1": 0.8, "2": 0.8, "3": 0.65}
    assert first_pruned["pruning"] == {
        "epoch": 3,
        "objective": 0.65,
        "best_objective": 0.65,
        "median": 0.4,
        "reference_trials": 5,
        "reason": "worse_than_median",
    }
    assert records[8]["pruning"]["median"] == pytest.approx(0.45)
    assert records[8]["pruning"]["reference_trials"] == 6
    assert result.best_result.objective == pytest.approx(0.1)
    assert [event.trial_id for event in result.events if event.event == "trial_pruned"] == [6, 8]


def test_median_startup_counts_completed_trials_only():
    executor = CurveExecutor([
        ((0.05, 0.05, 0.05), "failed"),
        *[((0.05, 0.05, 0.05, 0.05), "completed")] * 4,
        ((0.8, 0.8, 0.8, 0.8), "completed"),
        ((0.9, 0.9, 0.9, 0.9), "completed"),
    ])
    result = create_search("random", executor, n_trials=7, pruner="median").run()

    assert [trial["result"]["status"] for trial in result.trials] == ["failed"] + ["completed"] * 5 + ["pruned"]
    assert executor.started_epochs[-2:] == [[1, 2, 3, 4], [1, 2, 3]]


def test_median_waits_for_minimum_reference_values():
    executor = CurveExecutor([
        ((0.1, 0.1, 0.1, 0.1), "completed"),
        ((0.8, 0.8, 0.8, 0.8), "completed"),
    ])
    result = create_search(
        "random", executor, n_trials=2, pruner=MedianPruner(startup_trials=1, min_trials=2),
    ).run()

    assert result.trials[-1]["result"]["status"] == "completed"
    assert executor.started_epochs[-1] == [1, 2, 3, 4]


def test_nonfinite_progress_is_failed_without_poisoning_search_or_json():
    class ContaminatedMetricsExecutor(CurveExecutor):
        def execute_with_progress(self, config, report_progress):
            result = super().execute_with_progress(config, report_progress)
            if result.status == "pruned":
                result.metrics["validation"] = float("nan")
            return result

    executor = ContaminatedMetricsExecutor([
        ((0.5, float("nan"), 0.4, 0.3), "completed"),
        ((0.3, 0.3, 0.3, 0.3), "completed"),
    ])
    result = create_search("random", executor, n_trials=2, pruner="median").run()

    assert [trial["result"]["status"] for trial in result.trials] == ["failed", "completed"]
    assert result.best_config == result.trials[1]["config"]
    assert not any(event.event == "trial_pruned" for event in result.events)
    json.dumps(result.to_dict(), allow_nan=False)


def test_median_configuration_requires_a_progressive_executor():
    def objective(config):
        return TrialResult(0.5)

    with pytest.raises(ValueError):
        create_search("random", objective, n_trials=1, pruner="median")

    result = create_search("random", objective, n_trials=1, pruner="none").run()
    assert [event.event for event in result.events] == ["observe", "decide", "execute", "feedback"]


def test_timed_search_records_pruning_and_refits_only_the_completed_winner(tmp_path):
    executor = CurveExecutor([
        *_completed_references(),
        ((0.8, 0.8, 0.65, 0.0), "completed"),
        ((0.08, 0.07, 0.06, 0.05), "completed"),
    ])
    output = tmp_path / "timed"
    status = run_timed_search(
        executor, SearchSpace(), budget_s=10, trials=7, seed=1, output=output,
        protocol={"task": "test"}, plot_ylabel="Objective", format_validation=str,
        format_epoch_validation=str, format_test=str, pruner="median",
    )

    assert status == 0
    report = _read_strict_json((output / "report.json").read_text(encoding="utf-8"))
    events = [_read_strict_json(line) for line in (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    pruned = report["trials"][5]["result"]
    assert pruned["status"] == "pruned"
    assert pruned["objective"] is None
    assert report["pruner"]["name"] == "median"
    assert report["search"]["stop_reason"] == "trial_limit"
    assert report["search"]["trial_counts"]["pruned"] == 1
    assert report["search"]["completed_epochs"] == 27
    assert events[0]["event"] == "pruner_config"
    assert events[0]["payload"]["warmup_epochs"] == 2
    assert [event["payload"]["epoch"] for event in events
            if event["event"] == "epoch_end" and event["trial_id"] == 5] == [1, 2, 3]
    assert any(event["event"] == "trial_pruned" and event["trial_id"] == 5 for event in events)
    assert executor.refit_configs == [report["trials"][6]["config"]]
    assert report["outer_test"]["status"] == "completed"


def test_timed_search_classifies_a_pruning_result_at_the_deadline_as_timeout(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(timed_search, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    class LatePruneExecutor(CurveExecutor):
        def execute_with_progress(self, config, report_progress, *, deadline=None, on_epoch=None):
            result = super().execute_with_progress(config, report_progress, deadline=deadline, on_epoch=on_epoch)
            if result.status == "pruned":
                clock[0] = deadline
            return result

    executor = LatePruneExecutor([*_completed_references(), ((0.8, 0.8, 0.65, 0.0), "completed")])
    output = tmp_path / "timed-out"
    run_timed_search(
        executor, SearchSpace(), budget_s=10, trials=7, seed=1, output=output,
        protocol={"task": "test"}, plot_ylabel="Objective", format_validation=str,
        format_epoch_validation=str, format_test=str, pruner="median",
    )

    report = _read_strict_json((output / "report.json").read_text(encoding="utf-8"))
    assert report["search"]["stop_reason"] == "time_budget"
    assert report["search"]["trial_counts"]["pruned"] == 0
    assert report["search"]["trial_counts"]["timed_out"] == 1
    assert len(report["trials"]) == 6
    timed_out = report["trials"][-1]["result"]
    assert timed_out["status"] == "timed_out"
    assert timed_out["intermediate_values"]["3"] == 0.65
    assert "pruning" not in timed_out
    assert not any(event["event"] == "trial_pruned" for event in report["events"])
