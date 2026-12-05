"""Read the Agent's evaluation artifacts without using held-out test scores."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import Any

from .schema import ExpertFeedback


def _number(value: Any) -> bool:
    try:
        return type(value) in {int, float} and isfinite(value)
    except OverflowError:
        return False


def _valid_json(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def _validation_trials(trials: list) -> list[tuple[float, dict]]:
    verified = []
    for trial in trials:
        if not isinstance(trial, dict):
            continue
        result, config = trial.get("result"), trial.get("config")
        if not isinstance(result, dict) or result.get("status") != "completed":
            continue
        objective = result.get("objective")
        if (_number(objective) and isinstance(config, dict) and config and _valid_json(config)
                and ("lr" not in config or _number(config["lr"]))):
            verified.append((objective, trial))
    return verified


def _prior_context(report: dict, seed: Any) -> dict:
    protocol = report.get("protocol")
    if protocol is not None and (not isinstance(protocol, dict) or not _valid_json(protocol)):
        raise ValueError("benchmark protocol must be a JSON object with finite values")
    findings = {}
    if protocol:
        findings["protocol"] = protocol
    if type(seed) is int:
        findings["seed"] = seed
    if isinstance(report.get("strategy"), str):
        findings["strategy"] = report["strategy"]
    return findings


def _candidate_feedback(findings: dict, winner: tuple[float, dict] | None) -> ExpertFeedback:
    if winner is None:
        return ExpertFeedback(expert="benchmark", summary="没有可用的已完成内层验证试验。", findings=findings)

    objective, trial = winner
    findings["best_validation_objective"] = objective
    if type(trial.get("trial_id")) is int:
        findings["best_trial_id"] = trial["trial_id"]
    protocol = findings.get("protocol", {})
    if isinstance(protocol.get("objective"), str) and protocol["objective"].strip():
        summary = f"历史内层验证最优目标值为 {objective:.6g}，配置可供同协议试验复验。"
        candidate = dict(trial["config"])
    else:
        summary = f"历史内层验证最优目标值为 {objective:.6g}，缺少可核对的指标协议。"
        candidate = None
    return ExpertFeedback(expert="benchmark", summary=summary, findings=findings, candidate=candidate)


def _read_search_report(report: dict) -> ExpertFeedback:
    trials = report["trials"]
    valid = _validation_trials(trials)
    findings = _prior_context(report, report.get("seed"))
    findings.update(kind="search_report", attempted_trials=len(trials), completed_validation_trials=len(valid))
    search = report.get("search")
    if isinstance(search, dict) and _number(search.get("elapsed_s")):
        findings["search_elapsed_s"] = search["elapsed_s"]
    return _candidate_feedback(findings, min(valid, key=lambda row: row[0], default=None))


def _read_evaluation(report: dict) -> ExpertFeedback:
    runs = report["runs"]
    if not runs or not all(isinstance(run, dict) for run in runs):
        raise ValueError("benchmark evaluation needs per-seed run objects")
    findings = _prior_context(report, None)
    primary_seed = findings.get("protocol", {}).get("seed")
    primary = next((run for run in runs if type(primary_seed) is int and run.get("seed") == primary_seed), runs[0])
    if type(primary.get("seed")) is int:
        findings["seed"] = primary["seed"]

    methods = {}
    winners = {}
    for method, run in primary.items():
        if method != "fixed_baseline" and not method.endswith("_search"):
            continue
        if not isinstance(run, dict) or not isinstance(run.get("trials"), list):
            continue
        valid = _validation_trials(run["trials"])
        methods[method] = {"attempted_trials": len(run["trials"]), "completed_validation_trials": len(valid)}
        if valid:
            winners[method] = min(valid, key=lambda row: row[0])
            methods[method]["best_validation_objective"] = winners[method][0]
    if not methods:
        raise ValueError("benchmark evaluation needs inner-validation trials for at least one method")

    findings.update(kind="evaluation", evaluation_runs=len(runs), methods=methods)
    method = min(winners, key=lambda name: winners[name][0], default=None)
    if method is not None:
        findings["best_method"] = method
    return _candidate_feedback(findings, winners.get(method))


def _read_pruner_comparison(report: dict) -> ExpertFeedback:
    numeric_fields = ("attempted_trials", "search_completed_epochs", "search_elapsed_s", "best_validation_objective")
    runs = {}
    for mode in ("none", "median"):
        run = report["runs"].get(mode)
        if isinstance(run, dict):
            runs[mode] = {name: run[name] for name in numeric_fields if _number(run.get(name))}
            if type(run.get("exit_code")) is int:
                runs[mode]["exit_code"] = run["exit_code"]
    if not any(runs.values()):
        raise ValueError("pruner comparison needs results for none or median")

    findings = _prior_context(report, report.get("seed"))
    for key in ("dataset", "data", "max_trials_per_mode", "max_epochs_per_trial", "budget_seconds_per_mode"):
        if isinstance(report.get(key), str) or _number(report.get(key)):
            findings[key] = report[key]
    findings.update(kind="pruner_comparison", modes=runs)
    matched = (report.get("same_candidate_prefix") is True
               and report.get("same_candidate_count_for_comparison") is True
               and len(runs) == 2 and all(run.get("exit_code") == 0 for run in runs.values())
               and _number(runs["none"].get("attempted_trials"))
               and runs["none"]["attempted_trials"] == runs["median"].get("attempted_trials"))
    findings["matched_candidates"] = matched
    if matched:
        baseline, median = runs["none"], runs["median"]
        deltas = {key: median[key] - baseline[key] for key in numeric_fields if key in median and key in baseline}
        findings["median_minus_none"] = {key: value for key, value in deltas.items() if _number(value)}
        summary = "同序列候选的剪枝对照提供搜索耗时、训练轮数和内层验证分数的差异。"
    else:
        summary = "剪枝对照缺少成功的同序列候选配对，保留各模式的观测值。"
    return ExpertFeedback(expert="benchmark", summary=summary, findings=findings)


def read_benchmark(path: Path) -> ExpertFeedback:
    """Read a timed search report, paired evaluation, or Pruner comparison."""
    with path.open(encoding="utf-8-sig") as handle:
        report = json.load(handle)
    if not isinstance(report, dict):
        raise ValueError("benchmark report must be a JSON object")
    if isinstance(report.get("trials"), list):
        return _read_search_report(report)
    if isinstance(report.get("runs"), list):
        return _read_evaluation(report)
    if isinstance(report.get("runs"), dict) and {"none", "median"} & report["runs"].keys():
        return _read_pruner_comparison(report)
    raise ValueError("expected an AutoML search report, evaluation, or Pruner comparison")
