"""Run Monitor, Critic and Rollback around a progressive training executor."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from itertools import count
from math import isfinite
from pathlib import Path
from time import perf_counter

from ..profiling.collectors import cuda_device_memory
from .critic import TrialEvidence
from .protocol import TrialResult


def _finite(value):
    return float(value) if value is not None and isfinite(value) else None


class TrialVerification:
    """Archive each verdict and restore the last verified config on failure."""

    def __init__(self, critic, executor, output, protocol, logger, deadline, on_epoch):
        self.critic = critic
        self.executor = executor
        self.output = output
        self.protocol = protocol
        self.logger = logger
        self.deadline = deadline
        self.on_epoch = on_epoch
        self._ids = count()
        self._history = output / "critic_history.jsonl"
        self._active = None
        self._replayed_epochs = 0
        self._replay_elapsed_s = 0.0

    def _attempt(self, directory: Path, config, report_progress):
        start = perf_counter()
        directory.mkdir(parents=True, exist_ok=False)
        log, curve_path, checkpoint = (
            directory / "training.jsonl", directory / "validation.json", directory / "checkpoint.bin",
        )
        curve, losses, memory = {}, [], []
        stop_requested = False
        with log.open("w", encoding="utf-8") as stream:
            def record_epoch(epoch, loss, validation):
                sample = None
                if hasattr(self.executor, "device_id") and getattr(self.executor, "device", "cuda") != "cpu":
                    sample = cuda_device_memory()
                fraction = None
                if sample is not None and sample["memory_total_bytes"] > 0:
                    fraction = sample["memory_used_bytes"] / sample["memory_total_bytes"]
                    memory.append(fraction)
                losses.append(float(loss))
                stream.write(json.dumps({
                    "epoch": epoch, "loss": _finite(loss), "validation": _finite(validation),
                    "gpu_memory_fraction": fraction,
                }, allow_nan=False) + "\n")
                stream.flush()
                self.on_epoch(epoch, loss, validation)

            def record_progress(epoch, objective):
                nonlocal stop_requested
                curve[str(epoch)] = _finite(objective)
                stop_requested = report_progress(epoch, objective)
                return stop_requested

            try:
                result = self.executor.execute_with_progress(
                    dict(config), record_progress, deadline=self.deadline, on_epoch=record_epoch,
                    checkpoint=checkpoint,
                )
            except Exception as exc:
                result = TrialResult(float("inf"), {"epochs_completed": len(losses)}, status="failed",
                                     error=f"{type(exc).__name__}: {exc}")

        curve_path.write_text(json.dumps(curve, allow_nan=False), encoding="utf-8")
        finished = perf_counter()
        if result.status in {"completed", "pruned"} and finished >= self.deadline:
            result = self._timeout(result)
        elif ((result.status == "completed" and (len(curve) != self.executor.epochs or stop_requested))
              or (result.status == "pruned" and (not stop_requested or not 0 < len(curve) < self.executor.epochs))):
            result = TrialResult(float("inf"), {"epochs_completed": len(losses)}, status="failed",
                                 error="训练进度与候选结束状态不一致")

        observed = deepcopy(self.protocol)
        observe_protocol = getattr(self.executor, "verification_protocol", None)
        if observe_protocol is not None:
            observed.update({key: value for key, value in observe_protocol().items() if key in observed})
        evidence = TrialEvidence(observed, log, curve_path, checkpoint, losses, max(memory, default=None))
        return result, evidence, finished - start

    @staticmethod
    def _timeout(result):
        return replace(result, objective=float("inf"), status="timed_out",
                       error="搜索预算已到期，校验未完成")

    def execute(self, config, report_progress):
        trial_id = next(self._ids)
        start = perf_counter()
        directory = self.output / "trials" / f"{trial_id:04d}"

        result, evidence, _ = self._attempt(directory / "candidate", config, report_progress)
        decision = self.critic.validate(result, evidence)
        replay = None
        if decision.status == "passed" and perf_counter() < self.deadline:
            repeated, repeated_evidence, replay_time = self._attempt(
                directory / "replay", config, lambda *_: False,
            )
            self._replayed_epochs += repeated.metrics.get("epochs_completed", 0)
            self._replay_elapsed_s += replay_time
            replay = {"status": repeated.status, "objective": _finite(repeated.objective),
                      "elapsed_s": replay_time, "evidence_dir": str(repeated_evidence.log.parent)}
            decision = self.critic.compare(result, evidence, repeated, repeated_evidence)
            if repeated.status == "timed_out":
                result = self._timeout(result)
        if result.status in {"completed", "pruned"} and perf_counter() >= self.deadline:
            result = self._timeout(result)
            decision = self.critic.validate(result, evidence)
        if decision.status == "failed" and result.status != "timed_out":
            result = TrialResult(float("inf"), {"epochs_completed": result.metrics.get("epochs_completed", 0)},
                                 status="failed", error=decision.reason)

        active = self._active
        if decision.status == "passed":
            active = {"trial_id": trial_id, "config": dict(config), "checkpoint": str(evidence.checkpoint)}
        rollback = decision.status == "failed"
        record = {"trial_id": trial_id, "config": dict(config), "status": result.status,
                  "objective": _finite(result.objective), "decision": decision.to_dict(), "replay": replay,
                  "protocol": evidence.protocol, "elapsed_s": perf_counter() - start,
                  "evidence_dir": str(evidence.log.parent), "active": active, "rollback": rollback}
        with self._history.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._active = active
        self.logger.emit("critic", trial_id, record=record)
        if rollback:
            self.logger.emit("rollback", trial_id, restored=self._active, reason=decision.reason)
        return result

    def summary(self):
        return {"history": str(self._history) if self._history.is_file() else None, "active": self._active,
                "replay_completed_epochs": self._replayed_epochs, "replay_elapsed_s": self._replay_elapsed_s,
                "max_replays_per_trial": 1}
