import json
import sys
from dataclasses import replace

import pytest

sys.path.insert(0, "code")

from eneuro.agent.critic import TrialCritic, TrialEvidence
from eneuro.agent.protocol import TrialResult


PROTOCOL = {"split": {"validation": [2, 3], "test": [4, 5]},
            "objective": "validation_error_rate", "baseline": "fixed"}


def _evidence(directory, *, objective=0.2, losses=(1.0, 0.8, 0.7), memory=None, protocol=PROTOCOL):
    directory.mkdir(parents=True)
    log, curve, checkpoint = (directory / name for name in ("training.jsonl", "curve.json", "checkpoint.bin"))
    log.write_text("".join(
        json.dumps({"epoch": epoch, "loss": loss, "validation": 1 - objective,
                    "gpu_memory_fraction": memory}) + "\n"
        for epoch, loss in enumerate(losses, 1)
    ), encoding="utf-8")
    curve.write_text(json.dumps({str(epoch): objective for epoch in range(1, len(losses) + 1)}), encoding="utf-8")
    checkpoint.write_bytes(b"local checkpoint")
    return TrialEvidence(protocol, log, curve, checkpoint)


def test_critic_requires_aligned_readable_evidence_and_preserves_it(tmp_path):
    evidence = _evidence(tmp_path / "candidate")
    critic = TrialCritic(PROTOCOL)
    result = TrialResult(0.2, {"epochs_completed": 3})
    paths = (evidence.log, evidence.curve, evidence.checkpoint)
    contents = [path.read_bytes() for path in paths]

    verdict = critic.validate(result, evidence)
    assert verdict.status == "passed"
    assert verdict.checks == ("completeness", "consistency", "anomalies")
    assert contents == [path.read_bytes() for path in paths]
    assert critic.validate(TrialResult(0.2, {"epochs_completed": 2}), evidence).reason.startswith("completeness")
    assert critic.validate(result, replace(evidence, log=tmp_path / "missing")).reason.startswith("completeness")
    evidence.curve.write_text('{"1": 0.2, "3": 0.2}', encoding="utf-8")
    assert critic.validate(result, evidence).reason.startswith("completeness")
    evidence.curve.write_bytes(contents[1])
    evidence.checkpoint.write_bytes(b"")
    assert "empty checkpoint" in critic.validate(result, evidence).reason


@pytest.mark.parametrize("field,value", [
    ("split", {"validation": [2, 4], "test": [3, 5]}),
    ("objective", "validation_mse"),
    ("baseline", "tuned"),
])
def test_critic_compares_protocol_with_frozen_reference(tmp_path, field, value):
    options = dict(PROTOCOL)
    critic = TrialCritic(options)
    options[field] = value
    evidence = _evidence(tmp_path / "candidate", protocol=options)

    verdict = critic.validate(TrialResult(0.2), evidence)
    assert verdict.status == "failed"
    assert verdict.reason.startswith("consistency")


@pytest.mark.parametrize("losses,memory,reason", [
    ((1.0, float("nan"), 0.8), None, "nonfinite"),
    ((1.0, 4.1, 4.2), None, "diverged"),
    ((1.0, 0.9, 0.8), 0.98, "GPU memory reached"),
])
def test_critic_detects_numeric_and_resource_anomalies(tmp_path, losses, memory, reason):
    evidence = _evidence(tmp_path / "candidate", losses=losses, memory=memory)
    verdict = TrialCritic(PROTOCOL).validate(TrialResult(0.2), evidence)
    assert verdict.status == "failed"
    assert reason in verdict.reason


def test_critic_preserves_early_stop_and_classifies_timeout_as_failure(tmp_path):
    evidence = _evidence(tmp_path / "candidate")
    critic = TrialCritic(PROTOCOL)
    pruned = TrialResult(float("inf"), status="pruned")
    assert critic.validate(pruned, evidence).status == "early_stop"
    assert critic.validate(pruned, None).status == "failed"
    timeout = TrialResult(float("inf"), status="timed_out", error="budget exceeded")
    assert critic.validate(timeout, None).to_dict() == {
        "status": "failed", "reason": "timed_out: budget exceeded", "checks": [], "details": {},
    }


def test_critic_compares_same_configuration_replay_with_tolerance(tmp_path):
    evidence = _evidence(tmp_path / "candidate")
    repeated = _evidence(tmp_path / "recheck", objective=0.21)
    original_result, repeated_result = TrialResult(0.2), TrialResult(0.21)

    verdict = TrialCritic(PROTOCOL, abs_tolerance=0.011).compare(
        original_result, evidence, repeated_result, repeated)
    assert verdict.status == "passed"
    assert verdict.checks[-1] == "reproducibility"
    assert verdict.to_dict()["details"]["replayed_objective"] == 0.21
    verdict = TrialCritic(PROTOCOL).compare(original_result, evidence, repeated_result, repeated)
    assert verdict.status == "failed"
    assert "outside tolerance" in verdict.reason


def test_critic_detects_mismatched_final_curve_and_nonfinite_result_metrics(tmp_path):
    evidence = _evidence(tmp_path / "candidate")
    critic = TrialCritic(PROTOCOL)
    assert "differs from objective" in critic.validate(TrialResult(0.22), evidence).reason
    assert "nonfinite" in critic.validate(
        TrialResult(0.2, {"per_target_mse": [0.2, float("inf")]}), evidence).reason
