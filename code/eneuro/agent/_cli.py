"""Shared event intake and verification arguments for the timed Agent demos."""

from __future__ import annotations

import argparse
import sys
import time
from math import isfinite
from pathlib import Path
from uuid import uuid4

from .events import EventListener
from .experts import EXPERT_IDS


def _expert_report(value: str) -> tuple[str, Path]:
    expert, _, path = value.partition("=")
    if expert not in EXPERT_IDS or not path:
        raise argparse.ArgumentTypeError(f"请使用 专家=路径，专家名称可选 {', '.join(EXPERT_IDS)}")
    return expert, Path(path)


def add_expert_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expert-report", metavar="EXPERT=PATH", action="append", type=_expert_report,
                        help="给专家配置本地报告路径，可重复为多个专家配置")


def expert_reports_from_args(args: argparse.Namespace) -> dict[str, Path]:
    return dict(getattr(args, "expert_report", None) or ())


def add_workflow_arguments(parser: argparse.ArgumentParser) -> None:
    add_expert_arguments(parser)
    parser.add_argument("--critic", action="store_true", help="校验候选产物并在搜索预算内复现通过的候选")
    parser.add_argument("--experiment-status", type=Path, help="定时读取外部实验的 JSON 状态快照")
    parser.add_argument("--event-inbox", type=Path, help="训练进程可追加事件的 JSONL 文件")
    parser.add_argument("--event-types", nargs="+", choices=("started", "anomaly", "threshold", "completed"),
                        default=("anomaly", "threshold"), help="触发搜索的事件类型，默认 anomaly threshold")
    parser.add_argument("--event-interval", type=float, default=1.0, help="事件轮询间隔，单位为秒")
    parser.add_argument("--event-polls", type=int, help="事件轮询上限，默认等待匹配事件")
    parser.add_argument("--event-max-runs", type=int, default=1, help="一次监听最多启动的搜索次数")


def run_from_sources(parser: argparse.ArgumentParser, args: argparse.Namespace, run) -> int:
    if args.experiment_status is None and args.event_inbox is None:
        return run(args)
    if not isfinite(args.event_interval) or args.event_interval <= 0:
        parser.error("--event-interval 必须是正数")
    if args.event_max_runs < 1 or (args.event_polls is not None and args.event_polls < 1):
        parser.error("--event-max-runs 和 --event-polls 必须是正整数")

    listener = EventListener(snapshot=args.experiment_status, inbox=args.event_inbox)
    statuses = []

    def dispatch(event):
        if event.event_type not in args.event_types or len(statuses) >= args.event_max_runs:
            return
        run_args = argparse.Namespace(**vars(args))
        run_args.output = args.output / f"event-{uuid4().hex}"
        run_args.trigger = event
        # Only the configured CLI runner and its local configuration can trigger work.
        statuses.append(run(run_args))

    polls = 0
    errors_seen = 0
    try:
        while len(statuses) < args.event_max_runs:
            listener.run_once(dispatch)
            errors = listener.errors
            for error in errors[errors_seen:]:
                print(f"[事件解析] {error}", file=sys.stderr)
            errors_seen = len(errors)
            polls += 1
            if len(statuses) >= args.event_max_runs or polls == args.event_polls or 130 in statuses:
                break
            time.sleep(args.event_interval)
    except KeyboardInterrupt:
        return 130
    if not statuses:
        print("[事件监听] 轮询结束，未收到匹配事件", file=sys.stderr)
        return 1
    return next((status for status in statuses if status != 0), 0)
