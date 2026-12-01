"""在 MNIST、车辆行为克隆或 DonkeyCar 上对比 AutoML 剪枝。"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from math import isfinite
from pathlib import Path

from automl_car_cuda import run as run_car
from automl_donkeycar_cuda import run as run_donkeycar
from automl_mnist_cuda import run as run_mnist

from eneuro.agent.search import DEFAULT_GP_KERNEL


ROOT = Path(__file__).resolve().parents[1]
VEHICLE_DATA = {
    "car": Path(r"D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data"),
    "donkeycar": Path(r"D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data"),
}
RUNNERS = {"mnist": run_mnist, "car": run_car, "donkeycar": run_donkeycar}


def dataset_path(dataset: str, provided: Path | None) -> Path:
    if provided is None:
        if dataset == "mnist":
            candidates = [
                base / "code" / "tests" / "testdata" / "MNIST_data" / "mnist.pkl"
                for base in (ROOT, ROOT.parents[1])
            ]
            provided = next((path for path in candidates if path.is_file()), candidates[0])
        else:
            provided = VEHICLE_DATA[dataset]
    path = provided.resolve()
    if dataset == "mnist":
        if not path.is_file():
            raise ValueError(f"找不到 MNIST 文件 {path}，请用 --data 指定 mnist.pkl")
    elif dataset == "car":
        nested = path / "data"
        if not (path / "driving_log.csv").is_file() and (nested / "driving_log.csv").is_file():
            path = nested
        if not (path / "driving_log.csv").is_file() or not (path / "IMG").is_dir():
            raise ValueError(f"找不到车辆数据 {path}，请用 --data-dir 指定包含 driving_log.csv 和 IMG 的目录")
    elif not path.is_dir():
        raise ValueError(f"找不到 DonkeyCar 数据目录 {path}，请用 --data-dir 指定图像目录")
    return path


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def positive_minutes(value: str) -> float:
    minutes = float(value)
    if not isfinite(minutes * 60) or minutes <= 0:
        raise argparse.ArgumentTypeError("必须是有限的正数")
    return minutes


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=RUNNERS, help="选择数据集")
    parser.add_argument("--pruner", choices=("none", "median", "both"), default="both",
                        help="关闭、启用 Median 或依次运行两种模式，默认 both")
    parser.add_argument("--data", "--data-dir", type=Path,
                        help="MNIST pickle 文件或车辆数据目录，省略时使用本地项目数据")
    parser.add_argument("--trials", type=positive_int, default=12,
                        help="每种模式启动的候选数上限，默认 %(default)s")
    parser.add_argument("--epochs", type=positive_int, default=6,
                        help="每个候选的最大训练轮数，默认 %(default)s")
    parser.add_argument("--budget-minutes", type=positive_minutes,
                        help="每种模式的搜索时间上限，MNIST 默认 20 分钟，车辆任务默认 120 分钟")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--output", type=Path, help="保存各模式报告和 comparison.json 的新目录")

    mnist = parser.add_argument_group("MNIST")
    mnist.add_argument("--train-samples", type=positive_int, default=55000)
    mnist.add_argument("--val-samples", type=positive_int, default=5000)
    mnist.add_argument("--test-samples", type=positive_int, default=10000)
    mnist.add_argument("--split-seed", type=int, default=0)
    mnist.add_argument("--backend", choices=("cupy", "rawmodule"), default="cupy")

    vehicles = parser.add_argument_group("Car Behavioral Cloning 与 DonkeyCar")
    vehicles.add_argument("--refit-epochs", type=positive_int, help="最终重训轮数，默认等于 --epochs")
    vehicles.add_argument("--max-samples", type=positive_int, help="筛选进入训练和评估划分的图像总数上限")
    vehicles.add_argument("--image-width", type=positive_int)
    vehicles.add_argument("--image-height", type=positive_int)
    vehicles.add_argument("--cameras", nargs="+", choices=("center", "left", "right"),
                          default=("center", "left", "right"), help="仅用于 Car Behavioral Cloning")
    return parser


def summarize_run(report: dict, mode: str, exit_code: int, wall_elapsed_s: float) -> dict:
    search, outer, total = report["search"], report["outer_test"], report["total"]
    best = report.get("best_result") or {}
    return {
        "report": f"{mode}/report.json",
        "exit_code": exit_code,
        "attempted_trials": search["attempted_trials"],
        "trial_counts": search["trial_counts"],
        "stop_reason": search["stop_reason"],
        "search_completed_epochs": search["completed_epochs"],
        "refit_completed_epochs": outer.get("epochs_completed", 0 if outer["status"] == "skipped" else None),
        "total_completed_epochs": total.get("completed_epochs"),
        "search_elapsed_s": search["elapsed_s"],
        "refit_elapsed_s": outer.get("elapsed_s", 0.0),
        "total_elapsed_s": total["elapsed_s"],
        "wall_elapsed_s": wall_elapsed_s,
        "best_validation_objective": best.get("objective"),
        "refit_status": outer["status"],
    }


def print_comparison(runs: dict, summary_path: Path) -> None:
    def display(value: int | float | None) -> str:
        if value is None:
            return "—"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    print("\n模式 | 尝试 | 完训 | 剪枝 | 搜索轮数 | 重训轮数 | 总轮数 | 搜索秒 | 重训秒 | 合计秒 | 运行墙钟秒 | 停止原因")
    for mode, result in runs.items():
        row = (
            result["attempted_trials"], result["trial_counts"]["completed"], result["trial_counts"]["pruned"],
            result["search_completed_epochs"], result["refit_completed_epochs"], result["total_completed_epochs"],
            result["search_elapsed_s"], result["refit_elapsed_s"], result["total_elapsed_s"], result["wall_elapsed_s"],
        )
        print(" | ".join([mode, *(display(value) for value in row), result["stop_reason"]]))
    print(f"对照报告 {summary_path}")


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    try:
        data = dataset_path(args.dataset, args.data)
    except ValueError as exc:
        parser.error(str(exc))
    args.data = args.data_dir = data
    if args.budget_minutes is None:
        args.budget_minutes = 20 if args.dataset == "mnist" else 120
    if args.dataset == "mnist" and args.refit_epochs is not None:
        parser.error("MNIST 最终重训沿用 --epochs，--refit-epochs 仅用于车辆任务")
    args.refit_epochs = args.refit_epochs or args.epochs
    width, height = (96, 48) if args.dataset == "car" else (160, 120)
    args.image_width = args.image_width or width
    args.image_height = args.image_height or height
    args.strategy, args.gp_kernel = "random", DEFAULT_GP_KERNEL

    modes = ("none", "median") if args.pruner == "both" else (args.pruner,)
    if "median" in modes and (args.trials < 6 or args.epochs < 4):
        print("默认 Median 至少需要 6 个候选且每个最多训练 4 轮，当前设置不会触发剪枝。", flush=True)

    output = args.output or ROOT / "artifacts" / f"pruner_{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"输出目录已存在，请换用新目录 {output}")
    runs, candidates = {}, {}
    for mode in modes:
        run_dir = output / mode
        run_args = argparse.Namespace(**{**vars(args), "pruner": mode, "output": run_dir})
        print(f"\n数据集 {args.dataset} | Pruner {mode} | 每轮验证", flush=True)
        start = time.perf_counter()
        exit_code = RUNNERS[args.dataset](run_args, record_progress=True)
        wall_elapsed_s = time.perf_counter() - start
        report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
        runs[mode] = summarize_run(report, mode, exit_code, wall_elapsed_s)
        candidates[mode] = [event["payload"]["config"] for event in report["events"] if event["event"] == "decide"]
        if exit_code == 130:
            break

    summary = {
        "dataset": args.dataset,
        "data": str(data),
        "seed": args.seed,
        "strategy": args.strategy,
        "max_trials_per_mode": args.trials,
        "max_epochs_per_trial": args.epochs,
        "max_refit_epochs": args.refit_epochs,
        "budget_seconds_per_mode": args.budget_minutes * 60,
        "runs": runs,
    }
    if "none" in runs and "median" in runs:
        common = min(len(candidates["none"]), len(candidates["median"]))
        prefix_matches = candidates["none"][:common] == candidates["median"][:common]
        matched = prefix_matches and all(
            run["attempted_trials"] == args.trials and run["stop_reason"] == "trial_limit"
            for run in runs.values()
        )
        summary["same_candidate_prefix"] = prefix_matches
        summary["same_candidate_count_for_comparison"] = matched
        if not matched:
            print("两组没有在相同候选序列上都跑到试验数上限，请结合实际尝试数和停止原因比较。", flush=True)

    summary_path = output / "comparison.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    print_comparison(runs, summary_path)
    exit_codes = [run["exit_code"] for run in runs.values()]
    return 130 if 130 in exit_codes else next((code for code in exit_codes if code), 0)


if __name__ == "__main__":
    raise SystemExit(main())
