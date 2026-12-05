"""实时演示主 Agent 调用五个专家。训练告警、GPU 数据和试验由脚本模拟。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp
from time import sleep
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import EXPERT_IDS, EventLogger, ExperimentEvent, ExpertAdvisor, SearchSpace, TrialResult, create_search


_NAMES = {
    "gpu_monitor": "GPU Monitor",
    "operator_optimization": "Operator Optimization",
    "ps_training": "PS Training",
    "transfer_learning": "Transfer Learning",
    "benchmark": "Benchmark",
}
_REASONS = {"trigger:threshold": "外部指标越界", "trial:failed": "试验失败"}
_USAGES = {
    "report_only": "写入报告",
    "batch_size_guidance": "为下一轮提供 batch size 建议",
    "follow_up_experiment": "加入后续对照实验计划",
    "candidate_queued": "加入候选复验队列",
}


class TerminalLogger(EventLogger):
    """在生产事件发出时立即打印，并保留带时间戳的事件记录。"""

    def __init__(self, *, details: bool) -> None:
        super().__init__()
        self.details = details

    def emit(self, event: str, trial_id: int | None = None, **payload: Any):
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        record = super().emit(event, trial_id, demo_time=timestamp, **payload)
        stage = "启动" if trial_id is None else f"试验 {trial_id + 1}"
        prefix = f"[{timestamp}] [{stage}]"

        if event == "trigger":
            print(f"{prefix} 收到事件 {payload['type']} · {payload['summary']}", flush=True)
        elif event == "expert_call":
            reason = _REASONS.get(payload["reason"], payload["reason"])
            print(f"{prefix} 调用 {_NAMES[payload['expert']]} · {reason} · {payload['path']}", flush=True)
        elif event == "expert_feedback":
            self._print_feedback(prefix, payload["consultation"])
        elif event == "expert_applied":
            application = payload["application"]
            old = json.dumps(application["proposed"], ensure_ascii=False)
            new = json.dumps(application["candidate"], ensure_ascii=False)
            print(f"{prefix} 采纳 {_NAMES[application['expert']]} · {old} → {new}", flush=True)
        elif event == "decide":
            print(f"{prefix} 开始试验 · {json.dumps(payload['config'], ensure_ascii=False)}", flush=True)
        elif event == "feedback":
            result = payload["result"]
            outcome = result["error"] or f"验证目标值 {result['objective']:.2f}"
            print(f"{prefix} 试验结果 {result['status']} · {outcome}", flush=True)
        return record

    def _print_feedback(self, prefix: str, consultation: dict[str, Any]) -> None:
        name = _NAMES[consultation["expert"]]
        if consultation["status"] != "ready":
            print(f"{prefix} 反馈 {name} · 读取失败 · {consultation['error']}", flush=True)
            return

        feedback = consultation["feedback"]
        findings = feedback["findings"]
        evidence = []
        if "latest_gpu_memory_fraction" in findings:
            evidence.append(f"显存占用 {findings['latest_gpu_memory_fraction']:.0%}")
        if "recommended_backend" in findings:
            evidence.append(f"建议后端 {findings['recommended_backend']}")
        if recommendation := findings.get("recommendation"):
            settings = {key: recommendation[key] for key in ("workers", "initialization") if key in recommendation}
            if settings:
                evidence.append(json.dumps(settings, ensure_ascii=False))
        if feedback["candidate"]:
            evidence.append(f"候选 {json.dumps(feedback['candidate'], ensure_ascii=False)}")

        usage = _USAGES.get(consultation["usage"], consultation["usage"])
        message = " · ".join((feedback["summary"], *evidence, usage))
        print(f"{prefix} 反馈 {name} · {message}", flush=True)
        if self.details:
            print(f"    {json.dumps(findings, ensure_ascii=False)}", flush=True)


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_gpu_report(path: Path, memory_percent: int) -> Path:
    return _write_json(path, {
        "last_sample": {"gpus": [{"index": 0, "name": "Demo GPU", "memory_percent": memory_percent}]},
        "timings": {"forward": {"wall_ms": {"count": 4, "mean": 12.0}}},
    })


def _prepare_inputs(output: Path, protocol: dict[str, Any]) -> dict[str, Path]:
    transfer = _write_json(output / "simulated_transfer.json", {
        "protocol": {"dataset": "demo", "model": "classifier", "split": "fixed", "epochs": 1,
                     "validation_metric": "accuracy", "direction": "maximize"},
        "runs": [{"initialization": "scratch", "seed": 1, "validation_value": 0.50},
                 {"initialization": "pretrained", "seed": 1, "validation_value": 0.60}],
    })
    benchmark = _write_json(output / "simulated_benchmark.json", {
        "protocol": protocol, "seed": 1,
        "trials": [{"config": {"lr": 0.0062, "batch_size": 32, "optimizer": "adam"},
                    "result": {"status": "completed", "objective": 0.23}}],
    })
    return {
        "gpu_monitor": _write_gpu_report(output / "simulated_gpu.json", 60),
        "operator_optimization": ROOT / "tests/artifacts/m1_09_benchmark.csv",
        "ps_training": ROOT / "doc/M2_MNIST_PS结果/results.csv",
        "transfer_learning": transfer,
        "benchmark": benchmark,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="同时显示专家的完整 findings JSON")
    parser.add_argument("--delay", type=float, default=0.7, help="模拟每次试验等待的秒数，设为 0 可快速验证")
    args = parser.parse_args()
    if not isfinite(args.delay) or args.delay < 0:
        parser.error("--delay 必须为有限的非负秒数")

    cache = ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="agent-experts-live-", dir=cache))
    protocol = {"task": "live-demo", "data": "simulated", "model": "classifier", "split_seed": 1,
                "objective": "validation_error_rate", "device": "Demo GPU", "device_id": 0}
    reports = _prepare_inputs(output, protocol)
    logger = TerminalLogger(details=args.details)
    space = SearchSpace(lr=(0.001, 0.1), batch_size=(16, 32), optimizer=("adam", "sgd"))
    advisor = ExpertAdvisor(reports, protocol, space, logger)
    trigger = ExperimentEvent.from_dict({
        "source": "算子监控", "type": "threshold", "object": {"experiment_id": "live-demo"},
        "summary": "模拟告警 · kernel latency 越界",
    })

    outcomes = iter(("模拟故障 · parameter server worker 未响应",
                     "模拟故障 · pretrained weights 加载失败", None))

    def execute(_config):
        sleep(args.delay)
        error = next(outcomes)
        if error is None:
            return TrialResult(0.37)
        if "parameter server" in error:
            _write_gpu_report(reports["gpu_monitor"], 95)
        return TrialResult(float("inf"), status="failed", error=error)

    print("本次演示复用仓库的算子和 PS 基准，GPU、迁移、历史验证分数和试验结果使用模拟数据。", flush=True)
    logger.emit("trigger", **trigger.to_dict())
    search = create_search("random", execute, space, n_trials=3, seed=1, logger=logger, expert_advisor=advisor)
    result = search.run(trigger=trigger)
    report_path, events_path = logger.write_report(output, result)

    called = {event.payload["expert"] for event in result.events if event.event == "expert_call"}
    ready = {item["expert"] for item in result.experts["consultations"] if item["status"] == "ready"}
    used = {item["expert"] for item in result.experts["applications"]}
    if called != set(EXPERT_IDS) or ready != called or used != {"benchmark", "gpu_monitor"}:
        raise RuntimeError(f"演示验证失败，请查看 {report_path}")
    print(f"验证通过，五个专家均被调用并返回反馈。\n报告 {report_path}\n事件 {events_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
