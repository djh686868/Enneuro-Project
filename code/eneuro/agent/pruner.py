"""Pruning policies for the Agent's sequential, single-objective search."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from statistics import median
from typing import Any


@dataclass(frozen=True)
class MedianPruner:
    """Compare the trial's best objective so far with completed peers at the same epoch."""

    startup_trials: int = 5
    warmup_epochs: int = 2
    interval_epochs: int = 1
    min_trials: int = 3

    def __post_init__(self) -> None:
        for name, minimum in (
            ("startup_trials", 0), ("warmup_epochs", 0), ("interval_epochs", 1), ("min_trials", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    def to_dict(self) -> dict[str, Any]:
        return {"name": "median", **asdict(self)}

    def evaluate(self, epoch: int, max_epochs: int, current: Mapping[str, float],
                 completed: Sequence[Mapping[str, float]]) -> dict[str, Any] | None:
        """Return decision details when pruning, or None to keep training."""
        first_check = self.warmup_epochs + 1
        if not first_check <= epoch < max_epochs or (epoch - first_check) % self.interval_epochs:
            return None

        if len(completed) < self.startup_trials:
            return None
        key = str(epoch)
        reference = [curve[key] for curve in completed if key in curve and isfinite(curve[key])]
        if len(reference) < self.min_trials:
            return None
        threshold = float(median(reference))
        if not isfinite(threshold):
            # The midpoint of large finite values can overflow when summed first.
            threshold = 2 * median([value / 2 for value in reference])
        best = min(current.values())
        if best <= threshold:
            return None
        return {
            "reason": "worse_than_median", "epoch": epoch, "objective": current[key],
            "best_objective": best, "median": threshold, "reference_trials": len(reference),
        }


def resolve_pruner(pruner: str | MedianPruner) -> MedianPruner | None:
    if isinstance(pruner, MedianPruner):
        return pruner
    if pruner == "none":
        return None
    if pruner == "median":
        return MedianPruner()
    raise ValueError("pruner must be 'none', 'median', or a MedianPruner instance")


def pruning_epochs(executor: Any) -> int:
    epochs = getattr(executor, "epochs", None)
    if (not callable(getattr(executor, "execute_with_progress", None))
            or type(epochs) is not int or epochs < 1):
        raise ValueError("epoch progress requires execute_with_progress and a positive executor.epochs")
    return epochs
