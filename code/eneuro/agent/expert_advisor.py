"""Route expert evidence to the existing serial AutoML search."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping
from math import isfinite
from pathlib import Path
from typing import Any

from .events import ExperimentEvent
from .experts import EXPERT_IDS, read_expert_report
from .logger import EventLogger
from .protocol import SearchSpace, TrialResult

_EXPERT_CONTEXT = {
    "gpu_monitor": ("gpu", "vram", "cuda", "oom", "out of memory", "memoryerror", "nonfinite", "nan", "loss", "显存"),
    "operator_optimization": ("operator", "kernel", "rawmodule", "cublas", "cudnn", "算子"),
    "ps_training": ("ps_training", "parameter server", "parameter_server", "distributed", "worker", "分布式", "参数服务器"),
    "transfer_learning": ("transfer", "pretrain", "weights", "checkpoint", "迁移", "预训练", "权重"),
    "benchmark": ("benchmark", "comparison", "baseline", "evaluation", "基准", "对照"),
}


def _relevant_experts(context: str) -> set[str]:
    context = context.casefold()
    return {expert for expert, terms in _EXPERT_CONTEXT.items() if any(term in context for term in terms)}


def _comparison_key(protocol: Mapping[str, Any]) -> str:
    conditions = {key: value for key, value in protocol.items() if key != "matplotlib"}
    return json.dumps(conditions, sort_keys=True, allow_nan=False)


class ExpertAdvisor:
    """Read configured artifacts and apply only advice allowed by the search space."""

    def __init__(self, reports: Mapping[str, str | Path], protocol: Mapping[str, Any],
                 space: SearchSpace, logger: EventLogger):
        unknown = set(reports) - set(EXPERT_IDS)
        if unknown:
            raise ValueError(f"unknown experts: {', '.join(sorted(unknown))}")
        self.reports = {expert: Path(path).resolve() for expert, path in reports.items()}
        ps = self.reports.get("ps_training")
        if ps is not None and ps.is_dir():
            self.reports["ps_training"] = ps / "results.csv"
        self.protocol = dict(protocol)
        self.space = space
        self.logger = logger
        self._versions = {}
        self._consultations = []
        self._applications = []
        self._follow_ups = {}
        self._benchmark_candidate = None
        self._gpu_memory_fraction = None

    def begin(self, trigger: ExperimentEvent | None = None) -> None:
        if trigger is None:
            self._consult(set(self.reports), "run_started")
            return
        context = " ".join((trigger.source, trigger.summary, *trigger.artifacts))
        experts = _relevant_experts(context) | {"benchmark"}
        if trigger.event_type in {"anomaly", "threshold"}:
            experts.add("gpu_monitor")
        self._consult(experts, f"trigger:{trigger.event_type}")

    def after_trial(self, trial_id: int, result: TrialResult) -> None:
        if result.status in {"failed", "timed_out", "pruned"}:
            experts = _relevant_experts(result.error or "")
            if result.status != "pruned":
                experts.add("gpu_monitor")
            self._consult(experts, f"trial:{result.status}", trial_id)

    def _consult(self, experts: set[str], reason: str, trial_id: int | None = None) -> None:
        for expert, path in self.reports.items():
            if expert not in experts:
                continue
            record = {"expert": expert, "path": str(path), "reason": reason, "trial_id": trial_id}
            try:
                file = path.stat()
                version = (file.st_dev, file.st_ino, file.st_mtime_ns, file.st_size)
                if self._versions.get(expert) == version:
                    continue
                self.logger.emit("expert_call", trial_id, expert=expert, path=str(path), reason=reason)
                feedback = read_expert_report(expert, path)
                usage = self._receive(expert, feedback.findings, feedback.candidate)
                self._versions[expert] = version
                record.update(status="ready", feedback=feedback.to_dict(), usage=usage)
            except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
                self._versions.pop(expert, None)
                self._clear(expert)
                record.update(status="unavailable", error=str(exc))
            self._consultations.append(record)
            self.logger.emit("expert_feedback", trial_id, consultation=record)

    def _clear(self, expert: str) -> None:
        self._follow_ups.pop(expert, None)
        if expert == "benchmark":
            self._benchmark_candidate = None
        elif expert == "gpu_monitor":
            self._gpu_memory_fraction = None

    def _receive(self, expert: str, findings: dict, candidate: dict | None) -> str:
        self._clear(expert)
        if expert == "benchmark":
            reference = findings.get("protocol")
            if candidate is None:
                return "report_only"
            if (not {"data", "objective"} <= self.protocol.keys() or not isinstance(reference, Mapping)
                    or _comparison_key(reference) != _comparison_key(self.protocol)):
                return "protocol_mismatch"
            if not self._in_space(candidate):
                return "outside_search_space"
            self._benchmark_candidate = candidate
            return "candidate_queued"

        if expert == "gpu_monitor":
            fraction = findings.get("latest_gpu_memory_fraction", findings.get("gpu_memory_fraction"))
            device_id = self.protocol.get("device_id")
            device_name = self.protocol.get("device")
            if (type(fraction) in (int, float) and 0.9 <= fraction <= 1.0
                    and type(device_id) is int and findings.get("device_id") == device_id
                    and isinstance(device_name, str) and isinstance(findings.get("device_name"), str)
                    and device_name.casefold() == findings["device_name"].casefold()):
                self._gpu_memory_fraction = fraction
                return "batch_size_guidance"
            return "report_only"

        recommendation = findings.get("recommendation")
        if expert == "operator_optimization" and findings.get("recommended_backend"):
            backend = findings["recommended_backend"]
            recommendation = {"backend": "rawmodule" if backend == "cuda_c" else backend,
                              "verified_operator_cases": findings["total_gpu_cases"]}
        if isinstance(recommendation, dict) and recommendation:
            if expert == "transfer_learning":
                recommendation = {**recommendation, "protocol": findings["protocol"]}
                if "weights" in findings:
                    recommendation["weights"] = findings["weights"]
            self._follow_ups[expert] = recommendation
            return "follow_up_experiment"
        return "report_only"

    def _in_space(self, candidate: dict) -> bool:
        if candidate.keys() != {"lr", "batch_size", "optimizer"}:
            return False
        lr = candidate["lr"]
        return (type(lr) in (float, int) and isfinite(lr) and self.space.lr[0] <= lr <= self.space.lr[1]
                and type(candidate["batch_size"]) is int and candidate["batch_size"] in self.space.batch_size
                and isinstance(candidate["optimizer"], str) and candidate["optimizer"] in self.space.optimizer)

    def choose(self, trial_id: int, proposed: dict, is_unseen: Callable[[Mapping], bool]) -> dict:
        candidate = proposed
        if self._benchmark_candidate is not None:
            prior = self._benchmark_candidate
            self._benchmark_candidate = None
            if is_unseen(prior):
                candidate = dict(prior)
                self._record_application("benchmark", trial_id, proposed, candidate)
        if self._gpu_memory_fraction is not None:
            for batch in sorted(set(self.space.batch_size), reverse=True):
                if batch >= candidate["batch_size"]:
                    continue
                smaller = {**candidate, "batch_size": int(batch)}
                if is_unseen(smaller):
                    self._record_application("gpu_monitor", trial_id, candidate, smaller,
                                             gpu_memory_fraction=self._gpu_memory_fraction)
                    candidate = smaller
                    self._gpu_memory_fraction = None
                    break
        return candidate

    def _record_application(self, expert: str, trial_id: int, proposed: dict, candidate: dict, **evidence) -> None:
        application = {"expert": expert, "trial_id": trial_id, "proposed": proposed, "candidate": candidate}
        if evidence:
            application["evidence"] = evidence
        self._applications.append(application)
        self.logger.emit("expert_applied", trial_id, application=application)

    def summary(self) -> dict[str, Any]:
        return {"consultations": list(self._consultations), "applications": list(self._applications),
                "follow_up_experiments": dict(self._follow_ups)}
