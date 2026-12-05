"""Compare scratch and pretrained initialization under a shared validation protocol."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from statistics import mean

from .schema import ExpertFeedback


def _text(value: object, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} 必须是非空字符串")
    return value.strip()


def _protocol_key(protocol: object) -> str:
    if not isinstance(protocol, dict):
        raise ValueError("缺少共享的迁移学习评估协议")
    for field in ("dataset", "model", "split", "validation_metric"):
        _text(protocol.get(field), f"protocol.{field}")
    if protocol.get("direction") not in ("minimize", "maximize"):
        raise ValueError("protocol.direction 必须是 minimize 或 maximize")
    epochs = protocol.get("epochs")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("protocol.epochs 必须是正整数")
    return json.dumps(protocol, sort_keys=True, allow_nan=False)


def read_transfer_learning(path: Path) -> ExpertFeedback:
    """Read a fixed-protocol validation comparison and match runs by training seed."""
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or not isinstance(document.get("runs"), list) or not document["runs"]:
        raise ValueError("迁移学习报告需要 protocol 和非空 runs 数组")
    protocol = document.get("protocol")
    reference = _protocol_key(protocol)
    variants: dict[str, dict[int, float]] = {"scratch": {}, "pretrained": {}}
    weights_seen = set()
    for run in document["runs"]:
        if not isinstance(run, dict):
            raise ValueError("runs 中的记录必须是 JSON 对象")
        if "protocol" in run and _protocol_key(run["protocol"]) != reference:
            raise ValueError("各运行的迁移学习评估协议必须一致")
        initialization = run.get("initialization")
        if initialization not in ("scratch", "pretrained"):
            raise ValueError("initialization 必须是 scratch 或 pretrained")
        seed = run.get("seed")
        if type(seed) is not int or seed < 0 or seed in variants[initialization]:
            raise ValueError("同一初始化方式的 seed 必须是唯一的非负整数")
        value = run.get("validation_value")
        if type(value) not in (float, int):
            raise ValueError("validation_value 必须是有限数字")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError("validation_value 超出浮点范围") from exc
        if not isfinite(value):
            raise ValueError("validation_value 必须是有限数字")
        variants[initialization][seed] = value
        if initialization == "pretrained":
            weights_seen.add(_text(run["weights"], "weights") if "weights" in run else None)

    if len(weights_seen) > 1:
        raise ValueError("同一迁移学习对照的预训练权重标识必须一致")
    scratch, pretrained = variants["scratch"], variants["pretrained"]
    seeds = sorted(scratch.keys() & pretrained.keys())
    sign = 1 if protocol["direction"] == "maximize" else -1
    pairs = [{"seed": seed, "scratch": scratch[seed], "pretrained": pretrained[seed],
              "pretrained_improvement": sign * (pretrained[seed] - scratch[seed])} for seed in seeds]
    improvements = [pair["pretrained_improvement"] for pair in pairs]
    if not all(isfinite(value) for value in improvements):
        raise ValueError("迁移学习对照的指标差值超出浮点范围")
    findings = {"artifact": str(path), "protocol": protocol, "pairs": pairs, "paired_runs": len(pairs),
                "unpaired_scratch_seeds": sorted(scratch.keys() - pretrained.keys()),
                "unpaired_pretrained_seeds": sorted(pretrained.keys() - scratch.keys())}
    weights = next(iter(weights_seen), None)
    if weights is not None:
        findings["weights"] = weights
    if not pairs:
        return ExpertFeedback(expert="transfer_learning", summary="缺少同种子的从零训练与预训练验证结果。",
                              findings=findings)
    findings["mean_pretrained_improvement"] = mean(improvements)
    if all(value > 0 for value in improvements):
        findings["recommendation"] = {"initialization": "pretrained", "paired_runs": len(pairs)}
        summary = f"同一评估协议下，{len(pairs)} 组配对验证结果均支持继续试验预训练初始化。"
    elif all(value < 0 for value in improvements):
        findings["recommendation"] = {"initialization": "scratch", "paired_runs": len(pairs)}
        summary = f"同一评估协议下，{len(pairs)} 组配对验证结果均支持继续试验从零初始化。"
    else:
        summary = f"已比较 {len(pairs)} 组配对验证结果，初始化方式的差异没有一致方向。"
    return ExpertFeedback(expert="transfer_learning", summary=summary, findings=findings)
