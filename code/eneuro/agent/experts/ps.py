"""Read synchronous parameter-server benchmarks and optional loss traces."""

from __future__ import annotations

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from .schema import ExpertFeedback


_WORKLOAD_FIELDS = ("dataset", "model", "dataset_size", "global_batch_size", "epochs", "steps")


def _csv_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            missing = required.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path.name} 缺少字段 {', '.join(sorted(missing))}")
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError(f"{path.name} 无法解析 CSV: {exc}") from exc
    if not rows:
        raise ValueError(f"{path.name} 没有记录")
    return rows


def _label(row: dict, key: str) -> str:
    label = row[key]
    if not label or not label.strip():
        raise ValueError(f"{key} 不能为空")
    return label.strip()


def _integer(row: dict, key: str, *, minimum: int = 1) -> int:
    try:
        value = int(row[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须为整数") from exc
    if value < minimum:
        raise ValueError(f"{key} 必须大于等于 {minimum}")
    return value


def _number(row: dict, key: str) -> float:
    try:
        value = float(row[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须为数字") from exc
    if not isfinite(value):
        raise ValueError(f"{key} 必须为有限值")
    return value


def _summarize_workload(conditions: tuple, repetitions: dict) -> dict:
    settings = []
    for workers, runs in sorted(repetitions.items()):
        settings.append({
            "workers": workers,
            "runs": len(runs),
            "median_job_samples_per_second": median(metrics[0] for metrics in runs.values()),
            "median_train_samples_per_second": median(metrics[1] for metrics in runs.values()),
            "median_communication_ratio": median(metrics[2] for metrics in runs.values()),
        })
    workload = dict(zip(_WORKLOAD_FIELDS, conditions, strict=True))
    recommendation = None
    if len(settings) > 1:
        # Prefer fewer workers when their measured wall-clock throughput ties.
        best = max(settings, key=lambda setting: setting["median_job_samples_per_second"])
        recommendation = {"workers": best["workers"], "backend": "ps", "metric": "job_samples_per_second",
                          "conditions": workload}
        if settings[0]["workers"] == 1:
            recommendation["speedup_vs_one_worker"] = (
                best["median_job_samples_per_second"] / settings[0]["median_job_samples_per_second"]
            )
    return {"conditions": workload, "settings": settings, "recommendation": recommendation}


def _loss_evidence(directory: Path) -> dict:
    evidence = {}
    comparison = directory / "equivalence_loss.csv"
    if comparison.is_file():
        rows = _csv_rows(comparison, {"step", "absolute_difference"})
        tracks = next((pair for pair in (("single_process_loss", "ps_two_worker_loss"),
                                         ("single_process_mse", "ps_two_worker_mse"))
                       if all(key in rows[0] for key in pair)), None)
        if tracks is None:
            raise ValueError("equivalence_loss.csv 缺少单进程与双 Worker PS 的 loss 列")
        ordered = sorted(rows, key=lambda row: _integer(row, "step"))
        steps = [_integer(row, "step") for row in ordered]
        if len(set(steps)) != len(steps):
            raise ValueError("equivalence_loss.csv 包含重复的 step")
        pairs = [tuple(_number(row, key) for key in tracks) for row in ordered]
        differences = [abs(single - distributed) for single, distributed in pairs]
        if not all(isfinite(value) for value in differences):
            raise ValueError("equivalence_loss.csv 的曲线差值超出浮点范围")
        evidence["equivalence"] = {
            "artifact": str(comparison), "steps": len(ordered), "first_step": steps[0], "last_step": steps[-1],
            "single_process_first_loss": pairs[0][0], "single_process_last_loss": pairs[-1][0],
            "ps_two_worker_first_loss": pairs[0][1], "ps_two_worker_last_loss": pairs[-1][1],
            "max_absolute_difference": max(differences),
        }
    curves = directory / "loss_curves.csv"
    if curves.is_file():
        rows = _csv_rows(curves, {"workers", "run", "step", "global_batch_mse"})
        runs: dict[tuple[int, int], dict[int, float]] = defaultdict(dict)
        for row in rows:
            if "backend" in row and _label(row, "backend").lower() != "ps":
                continue
            trace = runs[(_integer(row, "workers"), _integer(row, "run", minimum=0))]
            step = _integer(row, "step")
            if step in trace:
                raise ValueError("loss_curves.csv 包含重复的 PS Worker/运行/step")
            trace[step] = _number(row, "global_batch_mse")
        if runs:
            evidence["curves"] = {
                "artifact": str(curves),
                "runs": [{"workers": workers, "run": run, "steps": len(trace),
                          "first_step": min(trace), "last_step": max(trace),
                          "first_loss": trace[min(trace)], "last_loss": trace[max(trace)]}
                         for (workers, run), trace in sorted(runs.items())],
            }
    return evidence


def read_ps_training(path: Path) -> ExpertFeedback:
    """Rank PS worker counts only within matching recorded workloads."""
    source = path / "results.csv" if path.is_dir() else path
    required = set(_WORKLOAD_FIELDS) | {"workers", "run", "job_samples_per_second",
                                      "train_samples_per_second", "communication_ratio"}
    rows = _csv_rows(source, required)
    workloads = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        # Older EnNeuro PS benchmark outputs predate the backend column.
        if "backend" in row and _label(row, "backend").lower() != "ps":
            continue
        labels = tuple(_label(row, key) for key in _WORKLOAD_FIELDS[:2])
        dimensions = tuple(_integer(row, key) for key in _WORKLOAD_FIELDS[2:])
        worker_runs = workloads[labels + dimensions][_integer(row, "workers")]
        run = _integer(row, "run", minimum=0)
        if run in worker_runs:
            raise ValueError("results.csv 包含同一 PS 配置的重复运行编号")
        job_rate = _number(row, "job_samples_per_second")
        train_rate = _number(row, "train_samples_per_second")
        fraction = _number(row, "communication_ratio")
        if job_rate <= 0 or train_rate <= 0 or not 0 <= fraction <= 1:
            raise ValueError("results.csv 的吞吐率或通信占比超出有效范围")
        worker_runs[run] = (job_rate, train_rate, fraction)
    if not workloads:
        raise ValueError("results.csv 没有 PS 运行记录")

    groups = [_summarize_workload(conditions, runs) for conditions, runs in sorted(workloads.items())]
    findings = {"artifact": str(source), "groups": groups}
    try:
        evidence = _loss_evidence(source.parent)
    except (OSError, ValueError) as exc:
        findings["convergence_error"] = str(exc)
    else:
        if evidence:
            findings["convergence"] = evidence
    recommendation = groups[0]["recommendation"] if len(groups) == 1 else None
    if recommendation:
        findings["recommendation"] = recommendation
        summary = f"同条件下 {recommendation['workers']} 个 PS Worker 的端到端吞吐中位数最高。"
    else:
        summary = f"已读取 {len(groups)} 组 PS 负载。Worker 结论按负载记录。"
    return ExpertFeedback(expert="ps_training", summary=summary, findings=findings)
