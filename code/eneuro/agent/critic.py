"""Read-only validation and same-configuration comparison for AutoML trials."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isclose, isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Literal

from .protocol import TrialResult


@dataclass(frozen=True)
class TrialEvidence:
    protocol: Mapping[str, Any]
    log: Path
    curve: Path
    checkpoint: Path
    losses: Sequence[float] = ()
    gpu_memory_fraction: float | None = None


@dataclass(frozen=True)
class CriticDecision:
    status: Literal["passed", "early_stop", "failed"]
    reason: str | None = None
    checks: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reason": self.reason, "checks": list(self.checks),
                "details": dict(self.details)}


def _protocol_key(protocol: Mapping[str, Any]) -> str:
    return json.dumps(dict(protocol), sort_keys=True, allow_nan=False)


def _finite_number(value: Any) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _finite_metrics(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(_finite_metrics(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite_metrics(item) for item in value)
    return not isinstance(value, Real) or isinstance(value, bool) or _finite_number(value)


def _read_evidence(evidence: TrialEvidence) -> tuple[list[dict], dict]:
    with Path(evidence.log).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    with Path(evidence.curve).open(encoding="utf-8") as stream:
        curve = json.load(stream)
    with Path(evidence.checkpoint).open("rb") as stream:
        # Check readability without deserializing an executable pickle payload.
        if not stream.read(1):
            raise ValueError("empty checkpoint")
    if not rows or not all(isinstance(row, dict) and {"epoch", "loss", "validation"} <= row.keys()
                           for row in rows):
        raise ValueError("training log needs epoch, loss and validation records")
    if not isinstance(curve, dict) or not curve:
        raise ValueError("validation curve must be a nonempty object keyed by epoch")
    return rows, curve


class TrialCritic:
    """Judge evidence and metrics without executing a trial or updating state."""

    def __init__(self, protocol: Mapping[str, Any], *, loss_growth_factor: float = 4.0,
                 loss_growth_patience: int = 2, gpu_memory_limit: float = 0.98,
                 abs_tolerance: float = 1e-6, rel_tolerance: float = 1e-4):
        if not _finite_number(loss_growth_factor) or loss_growth_factor <= 1:
            raise ValueError("loss_growth_factor must be finite and greater than 1")
        if type(loss_growth_patience) is not int or loss_growth_patience < 1:
            raise ValueError("loss_growth_patience must be a positive integer")
        if not _finite_number(gpu_memory_limit) or not 0 < gpu_memory_limit <= 1:
            raise ValueError("gpu_memory_limit must be in (0, 1]")
        if any(not _finite_number(value) or value < 0 for value in (abs_tolerance, rel_tolerance)):
            raise ValueError("reproduction tolerances must be finite and nonnegative")
        self._protocol = _protocol_key(protocol)
        self.loss_growth_factor = loss_growth_factor
        self.loss_growth_patience = loss_growth_patience
        self.gpu_memory_limit = gpu_memory_limit
        self.abs_tolerance = abs_tolerance
        self.rel_tolerance = rel_tolerance

    def validate(self, result: TrialResult, evidence: TrialEvidence | None) -> CriticDecision:
        if result.status not in {"completed", "pruned"}:
            return CriticDecision("failed", f"{result.status}: {result.error or 'trial did not finish'}")
        if evidence is None:
            return CriticDecision("failed", "completeness: missing trial evidence")
        try:
            rows, curve = _read_evidence(evidence)
        except (OSError, ValueError) as exc:
            return CriticDecision("failed", f"completeness: {exc}")

        expected_epochs = range(1, len(rows) + 1)
        completed_epochs = result.metrics.get("epochs_completed", len(rows))
        if (any(type(row["epoch"]) is not int or row["epoch"] != epoch
                for epoch, row in zip(expected_epochs, rows, strict=True))
                or curve.keys() != {str(epoch) for epoch in expected_epochs}
                or type(completed_epochs) is not int or completed_epochs != len(rows)):
            return CriticDecision("failed", "completeness: log, curve and completed epochs disagree")

        checks = ("completeness",)
        try:
            consistent = _protocol_key(evidence.protocol) == self._protocol
        except (TypeError, ValueError):
            consistent = False
        if not consistent:
            return CriticDecision("failed", "consistency: trial protocol differs from the reference", checks)

        checks += ("consistency",)
        losses = [row["loss"] for row in rows]
        memory = [row["gpu_memory_fraction"] for row in rows
                  if row.get("gpu_memory_fraction") is not None]
        if evidence.gpu_memory_fraction is not None:
            memory.append(evidence.gpu_memory_fraction)
        if (not all(_finite_number(value) for value in (*losses, *evidence.losses, *curve.values()))
                or not all(_finite_number(row["validation"]) for row in rows)
                or not _finite_metrics(result.metrics)
                or (result.status == "completed" and not _finite_number(result.objective))):
            return CriticDecision("failed", "anomalies: nonfinite or invalid loss, validation or objective", checks)
        if any(not _finite_number(value) or not 0 <= value <= 1 for value in memory):
            return CriticDecision("failed", "anomalies: invalid GPU memory fraction", checks)
        if any(value >= self.gpu_memory_limit for value in memory):
            return CriticDecision("failed", "anomalies: GPU memory reached the configured limit", checks)

        lowest, high_epochs = losses[0], 0
        for loss in losses[1:]:
            margin = (self.loss_growth_factor - 1) * max(abs(lowest), 1e-12)
            high_epochs = high_epochs + 1 if loss - lowest > margin else 0
            if high_epochs >= self.loss_growth_patience:
                return CriticDecision("failed", "anomalies: training loss diverged", checks)
            lowest = min(lowest, loss)

        checks += ("anomalies",)
        if result.status == "pruned":
            return CriticDecision("early_stop", "trial was pruned", checks)
        if not isclose(curve[str(len(rows))], result.objective, rel_tol=1e-12, abs_tol=1e-12):
            return CriticDecision("failed", "consistency: final validation curve point differs from objective",
                                  ("completeness", "anomalies"))
        return CriticDecision("passed", checks=checks)

    def compare(self, result: TrialResult, evidence: TrialEvidence, rerun: TrialResult,
                rerun_evidence: TrialEvidence | None) -> CriticDecision:
        original = self.validate(result, evidence)
        if original.status != "passed":
            return original
        repeated = self.validate(rerun, rerun_evidence)
        if repeated.status != "passed":
            return CriticDecision("failed", f"reproducibility: replay failed validation ({repeated.reason})",
                                  original.checks)

        details = {"objective": float(result.objective), "replayed_objective": float(rerun.objective),
                   "abs_tolerance": self.abs_tolerance, "rel_tolerance": self.rel_tolerance}
        if not isclose(result.objective, rerun.objective,
                       rel_tol=self.rel_tolerance, abs_tol=self.abs_tolerance):
            return CriticDecision("failed", "reproducibility: replay objective outside tolerance",
                                  original.checks, details)
        return CriticDecision("passed", checks=(*original.checks, "reproducibility"), details=details)
