"""Verify expert consultations reach candidate decisions and saved reports."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import EXPERT_IDS, ExperimentEvent, ExpertAdvisor, EventLogger, SearchSpace, TrialResult, create_search
from eneuro.agent.evaluation import run_evaluation
from eneuro.agent.timed_search import run_timed_search


SPACE = SearchSpace(lr=(0.001, 0.1), batch_size=(16, 32), optimizer=("adam", "sgd"))
PROTOCOL = {"task": "mnist", "data": "fixture", "model": "classifier", "split_seed": 5,
            "objective": "validation_error_rate", "test_metric": "test_error_rate"}
PRIOR = {"lr": 0.0062, "batch_size": 32, "optimizer": "adam"}


def _write(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _gpu(path, fraction):
    return _write(path, {"last_sample": {"gpus": [
        {"index": 0, "name": "Test GPU", "memory_percent": fraction},
    ]}})


def _benchmark(path, protocol, config):
    return _write(path, {"protocol": protocol, "seed": 1, "outer_test": {"test_error_rate": 0.0},
                         "trials": [{"config": config, "result": {"status": "completed", "objective": 0.01}}]})


def test_cpu_evaluation_reads_five_experts_and_remeasures_prior_candidate(tmp_path):
    transfer = _write(tmp_path / "transfer.json", {
        "protocol": {"dataset": "fixture", "model": "classifier", "split": "fixed", "epochs": 1,
                     "validation_metric": "accuracy", "direction": "maximize"},
        "runs": [{"initialization": "scratch", "seed": 1, "validation_value": 0.5},
                 {"initialization": "pretrained", "seed": 1, "validation_value": 0.6}],
    })
    reports = {"gpu_monitor": _gpu(tmp_path / "gpu.json", 95),
               "operator_optimization": ROOT / "tests/artifacts/m1_09_benchmark.csv",
               "ps_training": ROOT / "doc/M2_MNIST_PS结果/results.csv",
               "transfer_learning": transfer,
               "benchmark": _benchmark(tmp_path / "prior.json", PROTOCOL, PRIOR)}
    calls = []

    class Executor:
        def execute(self, config):
            calls.append(dict(config))
            return TrialResult(0.37)

        def evaluate_final(self, config):
            return {"test_error_rate": 0.42}

    baseline = {"lr": 0.0031, "batch_size": 16, "optimizer": "sgd"}
    output = tmp_path / "evaluation"
    result = run_evaluation(lambda seed: Executor(), SPACE, baseline_config=baseline, n_trials=1, seed=1,
                            runs=1, output=output, protocol=PROTOCOL, expert_reports=reports)
    assert calls == [PRIOR, baseline]
    assert result.best_result.objective == 0.37
    assert [(call["expert"], call["status"]) for call in result.experts["consultations"]] == [
        (expert, "ready") for expert in EXPERT_IDS
    ]
    expert_events = [event for event in result.events if event.event in {"expert_call", "expert_feedback"}]
    assert [event.event for event in expert_events] == ["expert_call", "expert_feedback"] * len(EXPERT_IDS)
    assert [event.payload["expert"] for event in expert_events[::2]] == list(EXPERT_IDS)
    assert [event.payload["consultation"]["expert"] for event in expert_events[1::2]] == list(EXPERT_IDS)
    assert [application["expert"] for application in result.experts["applications"]] == ["benchmark"]
    follow_ups = result.experts["follow_up_experiments"]
    assert {"operator_optimization", "ps_training", "transfer_learning"} == follow_ups.keys()
    evaluation = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["runs"][0]["experts"] == result.experts


def test_gpu_report_arriving_after_failure_guides_next_candidate_only(tmp_path):
    telemetry = tmp_path / "gpu.json"
    operator = ROOT / "tests/artifacts/m1_09_benchmark.csv"
    trigger = ExperimentEvent.from_dict({"source": "算子监控", "type": "threshold",
                                        "object": {"experiment_id": "training"}, "summary": "kernel latency"})
    chosen_batches = []

    class Executor:
        def execute(self, config, *, deadline, on_epoch):
            chosen_batches.append(config["batch_size"])
            if len(chosen_batches) == 1:
                _gpu(telemetry, 95)
                return TrialResult(float("inf"), status="failed", error="CUDA OutOfMemoryError")
            return TrialResult(0.5)

        def evaluate_final(self, config, *, on_epoch, checkpoint):
            return {"test_error_rate": 0.5}

    output = tmp_path / "timed"
    status = run_timed_search(
        Executor(), SPACE, budget_s=10, trials=3, seed=1, output=output,
        protocol={**PROTOCOL, "device": "Test GPU", "device_id": 0}, trigger=trigger,
        plot_ylabel="error", format_validation=str, format_epoch_validation=str, format_test=str,
        expert_reports={"gpu_monitor": telemetry, "operator_optimization": operator,
                        "transfer_learning": tmp_path / "not-consulted.json"},
    )
    assert status == 0
    assert chosen_batches == [32, 16, 32]
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert [(call["expert"], call["status"], call["reason"]) for call in report["experts"]["consultations"]] == [
        ("gpu_monitor", "unavailable", "trigger:threshold"),
        ("operator_optimization", "ready", "trigger:threshold"),
        ("gpu_monitor", "ready", "trial:failed"),
    ]
    [application] = report["experts"]["applications"]
    assert application["trial_id"] == 1
    assert application["evidence"]["gpu_memory_fraction"] == 0.95
    assert application["candidate"] == report["trials"][1]["config"]


@pytest.mark.parametrize(("protocol", "config", "usage"), [
    ({**PROTOCOL, "split_seed": 9}, PRIOR, "protocol_mismatch"),
    (PROTOCOL, {**PRIOR, "batch_size": 128}, "outside_search_space"),
])
def test_expert_candidate_preserves_search_when_conditions_differ(tmp_path, protocol, config, usage):
    logger = EventLogger()
    advisor = ExpertAdvisor({"benchmark": _benchmark(tmp_path / "prior.json", protocol, config)},
                            PROTOCOL, SPACE, logger)
    executor = lambda config: TrialResult(0.2)
    baseline = create_search("random", executor, SPACE, n_trials=1, seed=1).run()
    advised = create_search("random", executor, SPACE, n_trials=1, seed=1, logger=logger, expert_advisor=advisor).run()
    assert advised.trials == baseline.trials
    assert advised.experts["consultations"][0]["usage"] == usage
    assert advised.experts["applications"] == []
