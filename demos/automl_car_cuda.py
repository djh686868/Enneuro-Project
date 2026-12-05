"""用 EnNeuro AutoML 搜索并重训 ResNet18 四目标驾驶回归模型。"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from eneuro.agent import CarBehavioralCloningExecutor, SearchSpace
from eneuro.agent._profiling import add_profiling_arguments, profiling_from_args
from eneuro.agent._cli import add_workflow_arguments, expert_reports_from_args, run_from_sources
from eneuro.agent.car_executor import STEERING_AUGMENTATION
from eneuro.agent.search import DEFAULT_GP_KERNEL, GP_KERNELS, SEARCH_STRATEGIES
from eneuro.agent.timed_search import run_timed_search


class _Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.terminal.write(text)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "data_merged",
                        help="包含 driving_log.csv 和 IMG/ 的目录")
    # 默认按墙钟时间停止搜索，快速验证时也可以额外限制候选数。
    parser.add_argument("--budget-minutes", type=float, default=120, help="搜索时间预算（分钟），默认 %(default)s")
    parser.add_argument("--trials", type=int, help="可选的试验数上限，默认仅按时间停止")
    parser.add_argument("--strategy", choices=SEARCH_STRATEGIES, default="random", help="搜索策略，默认随机搜索")
    parser.add_argument("--gp-kernel", choices=GP_KERNELS, default=DEFAULT_GP_KERNEL,
                        help="贝叶斯优化使用的 GP 核，默认 %(default)s")
    parser.add_argument("--pruner", choices=("none", "median"), default="none", help="可选的中位数剪枝")
    parser.add_argument("--epochs", type=int, default=10, help="每个候选配置的训练轮数，默认 %(default)s")
    parser.add_argument("--refit-epochs", type=int, default=30, help="最佳配置最终重训的轮数，默认 %(default)s")
    parser.add_argument("--refit-validate-every", type=int, default=0,
                        help="每隔几轮验证并保存最佳权重，0 表示完整开发集重训且保存最后一轮")
    parser.add_argument("--image-width", type=int, default=96)
    parser.add_argument("--image-height", type=int, default=48)
    parser.add_argument("--cameras", nargs="+", choices=("center", "left", "right"),
                        default=("center", "left", "right"))
    parser.add_argument("--selection", choices=("center-steering", "normalized-mse"), default="center-steering",
                        help="AutoML 选参指标，默认使用中心摄像头的转向误差")
    parser.add_argument("--augment", action="store_true", help="训练时随机翻转、平移和改变亮度")
    parser.add_argument("--turn-weight", type=float, default=1.0, help="弯道样本在中心转向 MSE 中的权重")
    parser.add_argument("--turn-threshold", type=float, default=0.1, help="弯道样本的绝对转向值阈值")
    parser.add_argument("--max-samples", type=int, help="快速验证时限制图像数量")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=(16, 32), help="搜索可选批大小")
    parser.add_argument("--lr-min", type=float, default=1e-4, help="搜索学习率下限")
    parser.add_argument("--lr-max", type=float, default=3e-3, help="搜索学习率上限")
    parser.add_argument("--optimizers", nargs="+", choices=("adam", "sgd", "momentum_sgd"),
                        default=("adam", "sgd"), help="搜索可选优化器")
    parser.add_argument("--log-every-batches", type=int, default=50,
                        help="每隔多少批记录一次训练进度，另记录每轮首尾两批")
    default_output = ROOT / "artifacts" / f"automl_car_cuda_{datetime.now():%Y%m%d_%H%M%S}"
    parser.add_argument("--output", type=Path, default=default_output, help="本次运行的新输出目录")
    parser.add_argument("--log-file", type=Path, help="训练日志路径，默认在输出目录旁生成同名 .log 文件")
    add_profiling_arguments(parser)
    add_workflow_arguments(parser)
    args = parser.parse_args()
    budget_s = args.budget_minutes * 60
    if not isfinite(budget_s) or budget_s <= 0:
        parser.error("--budget-minutes 必须是正数")
    if min(args.epochs, args.refit_epochs, args.image_width, args.image_height) < 1:
        parser.error("训练轮数和图像宽高必须是正整数")
    if args.trials is not None and args.trials < 1:
        parser.error("--trials 必须是正整数")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples 必须是正整数")
    if min(args.log_every_batches, *args.batch_sizes) < 1:
        parser.error("批大小和日志间隔必须是正整数")
    if args.selection == "center-steering" and "center" not in args.cameras:
        parser.error("中心摄像头转向评估需要 --cameras 包含 center")
    if not 0 < args.lr_min < args.lr_max < float("inf"):
        parser.error("学习率上下限必须是有限正数，且上限大于下限")
    if (not isfinite(args.turn_weight) or args.turn_weight < 1 or not 0 < args.turn_threshold <= 1
            or (args.turn_weight != 1 and args.selection != "center-steering")):
        parser.error("弯道加权需要中心摄像头转向评估，权重至少为 1，阈值在 (0, 1] 内")
    if args.refit_validate_every < 0:
        parser.error("--refit-validate-every 不能为负数")

    log_path = args.log_file or args.output.with_name(args.output.name + ".log")
    if log_path.resolve().is_relative_to(args.output.resolve()):
        parser.error("--log-file 必须放在本次运行的新输出目录之外")
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("x", encoding="utf-8", buffering=1)
    except OSError as exc:
        parser.exit(1, f"无法创建训练日志 {log_path}：{exc}\n")
    with stream, redirect_stdout(_Tee(sys.stdout, stream)), redirect_stderr(_Tee(sys.stderr, stream)):
        print(f"训练日志 {log_path.resolve()} | {datetime.now().astimezone().isoformat(timespec='seconds')}",
              flush=True)
        try:
            return run(args)
        except Exception as exc:
            traceback.print_exception(exc)
            return 1


def run(args: argparse.Namespace, *, record_progress: bool = False) -> int:
    device = getattr(args, "device", "cuda")
    log_interval = getattr(args, "log_every_batches", None)
    center_steering = getattr(args, "selection", "normalized-mse") == "center-steering"
    augment = getattr(args, "augment", False)
    refit_validate_every = getattr(args, "refit_validate_every", 0)
    turn_weight = getattr(args, "turn_weight", 1.0)
    turn_threshold = getattr(args, "turn_threshold", 0.1)
    space = SearchSpace(lr=(getattr(args, "lr_min", 1e-4), getattr(args, "lr_max", 3e-3)),
                        batch_size=tuple(getattr(args, "batch_sizes", (16, 32))),
                        optimizer=tuple(getattr(args, "optimizers", ("adam", "sgd"))))
    search_space = {"lr_log_uniform": list(space.lr), "batch_size": list(space.batch_size),
                    "optimizer": list(space.optimizer)}

    def show_batch(metrics: dict) -> None:
        batch, batches = metrics["batch"], metrics["batches"]
        if batch != 1 and batch != batches and batch % log_interval:
            return
        samples, total = metrics["samples"], metrics["total_samples"]
        ratio = samples / total
        filled = int(ratio * 20)
        bar = "#" * filled + "." * (20 - filled)
        label = "搜索" if metrics["phase"] == "search" else "重训"
        print(f"  [{label}] epoch {metrics['epoch']}/{metrics['epochs']} [{bar}] {ratio:6.1%} | "
              f"batch {batch}/{batches} | 图片 {samples}/{total} | "
              f"batch MSE {metrics['loss']:.6f} | 已用 {metrics['elapsed_s']:.1f}s", flush=True)

    executor = CarBehavioralCloningExecutor(
        args.data_dir, device=device, backend="cupy", device_id=args.device_id, seed=args.seed,
        epochs=args.epochs, refit_epochs=args.refit_epochs, image_size=(args.image_width, args.image_height),
        max_samples=args.max_samples, cameras=tuple(args.cameras), model="resnet18",
        on_batch=show_batch if log_interval else None, select_center_steering=center_steering,
        augment=augment, turn_weight=turn_weight, turn_threshold=turn_threshold,
        refit_validate_every=refit_validate_every,
    )
    device_name = executor.device_name
    backend = "CUDA CuPy" if device == "cuda" else "NumPy"
    print(f"设备 {device_name} | {backend} | EnNeuro ResNet18 四目标回归", flush=True)
    print(f"数据目录 {executor.data_dir}", flush=True)
    splits = executor.split_metadata()
    counts = "/".join(f"{splits[name]['images']:,}" for name in ("train", "validation", "test"))
    print(f"训练/验证/测试 {counts} 张 | {args.image_width}×{args.image_height}", flush=True)
    search_limit = f"最多 {args.trials} 组" if args.trials is not None else "按时间预算"
    print(f"搜索{search_limit}，每组 {args.epochs} epoch | 最终重训 {args.refit_epochs} epoch，单独计时",
          flush=True)
    print(f"搜索空间 {json.dumps(search_space)}", flush=True)
    if refit_validate_every:
        print(f"重训每 {refit_validate_every} epoch 评估验证集，导出验证最优权重", flush=True)
    print(f"回归目标 {', '.join(executor.target_names)}", flush=True)
    objective = executor.selection_metric
    score_label = {"steering_weighted_mse": "中心转向加权 MSE", "steering_mse": "中心转向 MSE",
                   "mse": "标准化 MSE"}[objective]
    print(f"选参指标 {score_label}", flush=True)
    print(f"摄像头 {', '.join(executor.cameras)} | RGB CHW float32 / 255 | 左右转向修正 ±0.2", flush=True)
    print(f"数据划分 {json.dumps(splits)}", flush=True)
    normalization = executor.target_normalization()
    print(f"训练集目标标准化 {json.dumps(normalization)}", flush=True)
    if augment:
        print(f"训练增强 {json.dumps(STEERING_AUGMENTATION)}", flush=True)
    if turn_weight > 1:
        print(f"选参加权 | 转向绝对值 ≥ {turn_threshold:g} 的样本权重为 {turn_weight:g}", flush=True)

    def format_test(scores: dict) -> str:
        per_target = scores["test_per_target"]
        fields = " | ".join(f"{name} MAE {per_target[name]['mae']:.4f}" for name in executor.target_names)
        if center_steering:
            fields = (f"中心转向 MSE {scores['test_steering_mse']:.6f} | "
                      f"直行基线 MSE {scores['test_straight_baseline_mse']:.6f} | {fields}")
        if turn_weight > 1:
            fields = (f"中心转向加权 MSE {scores['test_steering_weighted_mse']:.6f} | "
                      f"加权直行基线 {scores['test_straight_baseline_weighted_mse']:.6f} | {fields}")
        if "selected_epoch" in scores:
            fields = f"采用第 {scores['selected_epoch']} 轮权重 | {fields}"
        return f"标准化 MSE {scores['test_mse']:.6f} | {fields}"

    def format_validation(mse: float) -> str:
        return f"{score_label} {mse:.6f}"

    return run_timed_search(
        executor, space,
        budget_s=args.budget_minutes * 60, trials=args.trials, seed=args.seed, output=args.output,
        strategy=args.strategy,
        gp_kernel=args.gp_kernel,
        profiling=profiling_from_args(args),
        pruner=getattr(args, "pruner", "none"),
        record_progress=record_progress,
        critic=getattr(args, "critic", False),
        trigger=getattr(args, "trigger", None),
        expert_reports=expert_reports_from_args(args),
        protocol={
            "task": "car_behavioral_cloning", "data": str(executor.data_dir),
            "model": "ResNet18Regressor", "device": device_name, "device_id": args.device_id,
            "backend": executor.backend if device == "cuda" else "numpy", "image_size": list(executor.image_size),
            "epochs": args.epochs, "refit_epochs": args.refit_epochs,
            "refit_validate_every": refit_validate_every, "search_space": search_space,
            "augmentation": STEERING_AUGMENTATION if augment else None,
            "turn_weight": turn_weight, "turn_threshold": turn_threshold,
            "max_samples": args.max_samples, "cameras": list(executor.cameras),
            "camera_correction": executor.camera_correction,
            "split_type": "grouped_contiguous_inner_holdout_and_chronological_outer_holdout",
            "splits": splits, "objective": f"val_{objective}", "test_metric": f"test_{objective}",
            "scoring_cameras": ["center"] if center_steering else list(executor.cameras),
            "target_names": list(executor.target_names), "target_normalization": normalization,
            "aggregate_metric": "mean_normalized_error_over_four_targets",
        },
        plot_ylabel={"steering_weighted_mse": "Best validation weighted steering MSE (center)",
                     "steering_mse": "Best validation steering MSE (center)",
                     "mse": "Best validation normalized MSE"}[objective],
        format_validation=format_validation,
        format_epoch_validation=format_validation,
        format_test=format_test,
    )


if __name__ == "__main__":
    raise SystemExit(main())
