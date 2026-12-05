import csv
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent.experts.gpu import analyze_gpu_profile, read_gpu_monitor
from eneuro.agent.experts.operators import read_operator_optimization


def _gpu(index, used):
    return {"index": index, "uuid": f"GPU-{index}", "name": f"Test GPU {index}",
            "memory_used_bytes": used, "memory_total_bytes": 1000}


def _timing(count, amount):
    return {"wall_ms": {"count": count, "mean": amount, "total": count * amount}}


def test_gpu_profile_selects_attributable_device_and_reads_live_samples(tmp_path):
    report = tmp_path / "profile.json"
    report.write_text(json.dumps({
        "schema_version": 1, "run_id": "test-run", "metadata": {"device_name": "Test GPU 0"},
        "peaks": {"gpus": {"GPU-0": _gpu(0, 880), "GPU-1": _gpu(1, 999)}},
        "timings": {"data_wait": _timing(3, 10), "forward": _timing(2, 12), "train": _timing(1, 100)},
    }), encoding="utf-8")
    samples = report.with_suffix(".samples.jsonl")
    samples.write_text(json.dumps({"gpus": [_gpu(0, 970)]}) + "\n{", encoding="utf-8")

    feedback = read_gpu_monitor(report)
    assert feedback.expert == "gpu_monitor"
    assert feedback.findings["device_name"] == "Test GPU 0"
    assert feedback.findings["device_uuid"] == "GPU-0"
    assert feedback.findings["gpu_memory_fraction"] == pytest.approx(0.97)
    assert feedback.findings["gpu_memory_scope"] == "device_wide"
    assert feedback.findings["bottleneck"] == "gpu_memory"
    assert [row["phase"] for row in feedback.findings["trainer_wall"]] == ["data_wait", "forward"]
    assert read_gpu_monitor(samples).findings["samples_read"] == 1


def test_gpu_profile_does_not_assign_multi_gpu_pressure_to_one_workload():
    feedback = analyze_gpu_profile({"peaks": {"gpus": {"GPU-0": _gpu(0, 100), "GPU-1": _gpu(1, 990)}}})
    assert "gpu_memory_fraction" not in feedback.findings
    assert feedback.findings["bottleneck"] is None
    assert feedback.findings["gpus"]["GPU-1"]["gpu_memory_fraction"] == pytest.approx(0.99)
    assert analyze_gpu_profile({"timings": {"forward": _timing(8, 20)}}).findings["bottleneck"] == "forward"
    with pytest.raises(ValueError, match="usable"):
        analyze_gpu_profile({})


def _benchmark_row(case, shape, backend, avg, **overrides):
    return {"case_id": case, "op": "conv2d", "shape": shape, "backend": backend,
            "effective_backend": backend, "status": "ok", "correct": "True", "avg_ms": avg,
            "native_cuda_c": backend == "cuda_c", "kernel_launches": '{"conv": 1}', **overrides}


def _write_benchmark(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_operator_expert_requires_matched_geometry_and_native_evidence(tmp_path):
    path = tmp_path / "m1_09_benchmark.csv"
    matched_case = [
        _benchmark_row("conv-a", "(1, 3, 8, 8)", "numpy", 1.0),
        _benchmark_row("conv-a", "(1, 3, 8, 8)", "cupy", 3.0),
        _benchmark_row("conv-a", "(1, 3, 8, 8)", "cuda_c", 2.0),
    ]
    _write_benchmark(path, matched_case)
    feedback = read_operator_optimization(path)
    assert feedback.findings["recommended_backend"] == "cuda_c"
    assert feedback.findings["matched_cases"][0]["speedup_vs_numpy"]["cuda_c"] == pytest.approx(0.5)
    assert feedback.findings["matched_cases"][0]["fastest_backend"] == "numpy"

    _write_benchmark(path, matched_case + [
        _benchmark_row("conv-a", "(1, 3, 16, 16)", "cupy", 4.0),
        _benchmark_row("conv-b", "(1, 3, 8, 8)", "cupy", 0.8),
        _benchmark_row("conv-b", "(1, 3, 8, 8)", "cuda_c", 0.1, effective_backend="cupy", status="fallback"),
        _benchmark_row("conv-b", "(1, 3, 8, 8)", "cuda_c", 0.1, kernel_launches="{}"),
    ])
    feedback = read_operator_optimization(path)
    assert feedback.findings["recommended_backend"] is None
    assert len(feedback.findings["matched_cases"]) == 1
    assert feedback.findings["excluded_rows"] == {"fallback": 1, "native_cuda_c_unverified": 1}


def test_operator_expert_reads_checked_in_benchmark():
    feedback = read_operator_optimization(ROOT / "tests" / "artifacts" / "m1_09_benchmark.csv")
    assert feedback.expert == "operator_optimization"
    assert feedback.findings["matched_cases"]
    assert any("cuda_c" in case["avg_ms"] for case in feedback.findings["matched_cases"])
