"""Cover the Benchmark expert against the three AutoML report schemas."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from eneuro.agent.experts.benchmark import read_benchmark


PROTOCOL = {
    "model": "EnNeuro LeNet", "task": "mnist", "data": "mnist.pkl", "objective": "validation_error_rate",
    "epochs": 2, "split_seed": 12,
}


def _write(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _trial(trial_id, lr, objective, status="completed"):
    return {
        "trial_id": trial_id, "config": {"lr": lr, "batch_size": 64, "optimizer": "adam"},
        "result": {"status": status, "objective": objective},
    }


def test_timed_benchmark_selects_exported_validation_results(tmp_path):
    report = {
        "protocol": PROTOCOL, "seed": 42, "strategy": "random", "search": {"elapsed_s": 3.0},
        "best_config": {"lr": 0.99}, "best_result": {"objective": -10}, "outer_test": {"test_error_rate": -50},
        "trials": [
            _trial(0, 0.002, 0.22), _trial(1, 0.003, 0.13), _trial(2, 0.01, 0.01, "pruned"),
            _trial(3, 0.02, 0.0, "failed"), _trial(4, 0.03, float("-inf")), _trial(5, 0.04, True),
            _trial(6, float("nan"), 0.0), _trial(7, 10 ** 320, 0.0),
        ],
    }

    feedback = read_benchmark(_write(tmp_path / "report.json", report))
    assert feedback.candidate == report["trials"][1]["config"]
    assert feedback.findings == {
        "kind": "search_report", "protocol": PROTOCOL, "seed": 42, "strategy": "random", "search_elapsed_s": 3.0,
        "attempted_trials": 8, "completed_validation_trials": 2, "best_validation_objective": 0.13, "best_trial_id": 1,
    }
    assert "outer_test" not in json.dumps(feedback.to_dict(), allow_nan=False)


def test_legacy_timed_report_without_protocol_is_diagnostic_only(tmp_path):
    feedback = read_benchmark(_write(tmp_path / "report.json", {"seed": 5, "trials": [_trial(0, 0.003, 0.2)]}))
    assert feedback.findings["best_validation_objective"] == 0.2
    assert feedback.candidate is None


def test_evaluation_uses_primary_seed_and_inner_scores(tmp_path):
    report = {
        "protocol": {**PROTOCOL, "seed": 42},
        "paired_comparison": {"metric": "test_error_rate", "mean_difference": -12.0},
        "runs": [
            {"seed": 43, "random_search": {"trials": [_trial(0, 0.001, 0.01)]}},
            {
                "seed": 42,
                "random_search": {"trials": [_trial(0, 0.003, 0.21)], "outer_test": {"test_error_rate": 0.02}},
                "fixed_baseline": {"trials": [_trial(0, 0.01, 0.20)], "outer_test": {"test_error_rate": 0.90}},
            },
        ],
    }

    feedback = read_benchmark(_write(tmp_path / "evaluation.json", report))
    assert feedback.findings["protocol"] == report["protocol"]
    assert feedback.findings["seed"] == 42
    assert feedback.findings["evaluation_runs"] == 2
    assert feedback.findings["best_method"] == "fixed_baseline"
    assert feedback.findings["methods"]["random_search"]["best_validation_objective"] == 0.21
    assert feedback.candidate == report["runs"][1]["fixed_baseline"]["trials"][0]["config"]
    assert "test_error_rate" not in json.dumps(feedback.to_dict(), allow_nan=False)


@pytest.mark.parametrize("matched", [False, True])
def test_pruner_comparison_reports_only_matched_deltas(tmp_path, matched):
    report = {
        "dataset": "mnist", "same_candidate_prefix": True, "same_candidate_count_for_comparison": matched,
        "runs": {
            "none": {"exit_code": 0, "attempted_trials": 12, "search_completed_epochs": 72, "search_elapsed_s": 7.0},
            "median": {"exit_code": 0, "attempted_trials": 12, "search_completed_epochs": 60, "search_elapsed_s": 2.5},
        },
    }

    feedback = read_benchmark(_write(tmp_path / "comparison.json", report))
    assert feedback.findings["matched_candidates"] is matched
    assert feedback.candidate is None
    if matched:
        assert feedback.findings["median_minus_none"]["search_completed_epochs"] == -12
        assert feedback.findings["median_minus_none"]["search_elapsed_s"] == -4.5
    else:
        assert "median_minus_none" not in feedback.findings


def test_rejects_an_outer_test_only_report(tmp_path):
    report = {"best_config": {"lr": 0.01}, "outer_test": {"test_error_rate": 0.02}}
    with pytest.raises(ValueError, match="expected an AutoML search report"):
        read_benchmark(_write(tmp_path / "unknown.json", report))
