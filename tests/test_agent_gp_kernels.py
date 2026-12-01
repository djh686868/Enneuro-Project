import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from eneuro.agent import (DEFAULT_GP_KERNEL, GP_KERNELS, BayesianOptimizationSearch,
                          SearchSpace, SyntheticObjectiveExecutor, TrialResult, create_search)
from eneuro.agent.timed_search import run_timed_search


@pytest.mark.parametrize("gp_kernel, covariance_at_one, covariance_at_two", [
    ("rbf", 0.6065306597126334, 0.1353352832366127),
    ("matern12", 0.3678794411714423, 0.1353352832366127),
    ("matern32", 0.4833577245965077, 0.1397313501923147),
    ("matern52", 0.5239941088318203, 0.1386602191385043),
])
def test_gp_covariance_matches_reference_values(gp_kernel, covariance_at_one, covariance_at_two):
    search = create_search("beyesian", SyntheticObjectiveExecutor(), gp_kernel=gp_kernel)
    # Consecutive points are one length scale apart, with ℓ = 1 / sqrt(2).
    points = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    expected = [[1.0, covariance_at_one, covariance_at_two],
                [covariance_at_one, 1.0, covariance_at_one]]

    np.testing.assert_allclose(search._kernel(points[:2], points), expected, rtol=1e-12, atol=0)


def test_bayesian_search_defaults_to_matern52_and_rejects_unknown_kernels():
    executor = SyntheticObjectiveExecutor()
    assert set(GP_KERNELS) == {"rbf", "matern12", "matern32", "matern52"}
    assert DEFAULT_GP_KERNEL == "matern52"
    assert BayesianOptimizationSearch(executor).gp_kernel == "matern52"
    assert create_search("beyesian", executor).gp_kernel == "matern52"
    with pytest.raises(ValueError, match="unknown GP kernel.*unsupported"):
        create_search("beyesian", executor, gp_kernel="unsupported")


@pytest.mark.parametrize("gp_kernel", GP_KERNELS)
def test_search_fits_gp_after_five_completed_trials(gp_kernel, monkeypatch):
    executor = SyntheticObjectiveExecutor()
    attempts = 0

    def fail_once(config):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return TrialResult(float("inf"), status="failed")
        return executor.execute(config)

    search = create_search("beyesian", fail_once, gp_kernel=gp_kernel, n_trials=7, seed=11)
    kernel_calls = []
    warmup_calls = []
    kernel = search._kernel
    random_config = search._random_config

    def record_kernel(left, right):
        kernel_calls.append((len(search.trials), len(left)))
        return kernel(left, right)

    def record_random_config():
        warmup_calls.append(len(search.trials))
        return random_config()

    monkeypatch.setattr(search, "_kernel", record_kernel)
    monkeypatch.setattr(search, "_random_config", record_random_config)
    result = search.run()

    assert [trial["result"]["status"] for trial in result.trials] == ["failed"] + ["completed"] * 6
    assert warmup_calls == list(range(6))
    assert kernel_calls == [(6, 5), (6, 5)]


@pytest.mark.parametrize("cli_kernel, expected_kernel", [(None, "matern52"), ("matern32", "matern32")])
def test_mnist_cli_configures_gp_kernel(cli_kernel, expected_kernel, tmp_path):
    script = Path(__file__).resolve().parents[1] / "demos" / "automl_mnist_agent.py"
    command = [sys.executable, "-B", str(script), "--strategy", "beyesian", "--trials", "6",
               "--train-samples", "64", "--val-samples", "32", "--test-samples", "32", "--output", str(tmp_path)]
    if cli_kernel is not None:
        command.extend(("--gp-kernel", cli_kernel))

    completed = subprocess.run(command, capture_output=True, text=True, errors="replace")

    assert completed.returncode == 0, completed.stderr
    evaluation = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert evaluation["gp_kernel"] == expected_kernel
    trials = evaluation["runs"][0]["beyesian_search"]["trials"]
    assert [trial["result"]["status"] for trial in trials] == ["completed"] * 6


def test_timed_search_rejects_invalid_kernel_before_starting(tmp_path):
    executor = Mock(spec=["execute", "evaluate_final"])
    output = tmp_path / "search"

    with pytest.raises(ValueError, match="unknown GP kernel.*unsupported"):
        run_timed_search(
            executor, SearchSpace(), budget_s=10, trials=6, seed=1, output=output,
            protocol={"task": "test"}, plot_ylabel="Objective", format_validation=str,
            format_epoch_validation=str, format_test=str, strategy="beyesian", gp_kernel="unsupported",
        )

    assert not output.exists()
    assert not executor.mock_calls
