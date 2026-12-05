import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent.experts.ps import read_ps_training
from eneuro.agent.experts.transfer import read_transfer_learning


def test_ps_reads_legacy_benchmark_and_paired_convergence():
    expert = read_ps_training(ROOT / "doc" / "M2_MNIST_PS结果")
    [group] = expert.findings["groups"]
    assert group["conditions"]["dataset"] == "mnist"
    assert group["conditions"]["global_batch_size"] == 64
    assert {setting["workers"] for setting in group["settings"]} == {1, 2, 4}
    assert expert.findings["recommendation"]["workers"] == 4
    convergence = expert.findings["convergence"]["equivalence"]
    assert convergence["steps"] > 1
    assert convergence["max_absolute_difference"] < 1e-12


def _ps_row(**changes):
    return {**{"backend": "ps", "dataset": "mnist", "model": "LeNetMNIST", "dataset_size": 128,
               "global_batch_size": 32, "epochs": 1, "steps": 4, "workers": 1, "run": 0,
               "job_samples_per_second": 200, "train_samples_per_second": 250, "communication_ratio": 0.2},
            **changes}


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_ps_groups_workloads_and_does_not_rank_ring_as_ps(tmp_path):
    results = tmp_path / "results.csv"
    _write_csv(results, [_ps_row(), _ps_row(workers=2, job_samples_per_second=250),
                         _ps_row(workers=2, run=1, job_samples_per_second=350),
                         _ps_row(backend="ring", workers=4, job_samples_per_second=800),
                         _ps_row(global_batch_size=64, steps=2, workers=8, job_samples_per_second=900)])
    curves = tmp_path / "loss_curves.csv"
    curve = {"backend": "ps", "workers": 2, "run": 0, "step": 1, "global_batch_mse": 0.23}
    _write_csv(curves, [curve, {**curve, "step": 2, "global_batch_mse": 0.1}, {**curve, "backend": "ring"}])
    expert = read_ps_training(results)
    first, second = expert.findings["groups"]
    assert first["settings"][1]["median_job_samples_per_second"] == 300
    assert first["recommendation"]["workers"] == 2
    assert first["recommendation"]["speedup_vs_one_worker"] == 1.5
    assert second["recommendation"] is None
    assert "recommendation" not in expert.findings
    [trace] = expert.findings["convergence"]["curves"]["runs"]
    assert (trace["first_loss"], trace["last_loss"]) == (0.23, 0.1)


def test_ps_duplicate_measurement_is_rejected(tmp_path):
    results = tmp_path / "duplicated.csv"
    _write_csv(results, [_ps_row(), _ps_row()])
    with pytest.raises(ValueError, match="重复"):
        read_ps_training(results)


def _transfer_doc(*runs, direction="maximize"):
    return {"protocol": {"dataset": "mnist", "model": "LeNet", "split": "holdout-v1",
                         "validation_metric": "accuracy" if direction == "maximize" else "val_mse",
                         "direction": direction, "epochs": 3}, "runs": list(runs)}


def _run(initialization, seed, value, **fields):
    return {"initialization": initialization, "seed": seed, "validation_value": value, **fields}


def _read_transfer(tmp_path, payload):
    path = tmp_path / "transfer.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return read_transfer_learning(path)


@pytest.mark.parametrize("direction,scratch,pretrained", [("maximize", 0.6, 0.9), ("minimize", 0.5, 0.2)])
def test_transfer_pairs_seeds_and_uses_only_validation(tmp_path, direction, scratch, pretrained):
    result = _read_transfer(tmp_path, _transfer_doc(
        _run("scratch", 2, scratch, test_accuracy=0.99),
        _run("pretrained", 2, pretrained, weights="known-source.safetensors", test_accuracy=0.01),
        _run("pretrained", 3, 0.95, weights="known-source.safetensors"), direction=direction,
    ))
    assert result.findings["recommendation"]["initialization"] == "pretrained"
    assert result.findings["paired_runs"] == 1
    assert result.findings["unpaired_pretrained_seeds"] == [3]
    assert result.findings["mean_pretrained_improvement"] == pytest.approx(0.3)
    assert "test_accuracy" not in json.dumps(result.to_dict())


def test_transfer_disagreement_or_no_pair_does_not_yield_recommendation(tmp_path):
    mixed = _read_transfer(tmp_path, _transfer_doc(
        _run("scratch", 1, 0.5), _run("pretrained", 1, 0.6),
        _run("scratch", 2, 0.65), _run("pretrained", 2, 0.6),
    ))
    no_pair = _read_transfer(tmp_path, _transfer_doc(_run("scratch", 1, 0.8), _run("pretrained", 2, 0.9)))
    assert "recommendation" not in mixed.findings
    assert "recommendation" not in no_pair.findings
    assert no_pair.findings["paired_runs"] == 0


def test_transfer_rejects_conflicting_protocol_and_test_only_result(tmp_path):
    data = _transfer_doc(_run("scratch", 1, 0.8), _run("pretrained", 1, 0.9))
    data["runs"][1]["protocol"] = {**data["protocol"], "split": "holdout-v2"}
    with pytest.raises(ValueError, match="协议必须一致"):
        _read_transfer(tmp_path, data)
    data["runs"][1] = {"initialization": "pretrained", "seed": 1, "test_accuracy": 0.89}
    with pytest.raises(ValueError, match="validation_value"):
        _read_transfer(tmp_path, data)
