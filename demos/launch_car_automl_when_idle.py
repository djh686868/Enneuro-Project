"""在 Ubuntu 上检查 GPU-0 和 GPU-2，空闲时启动一次车辆 AutoML 训练。"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_INDICES = (0, 2)


def log(message: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def gpu_status() -> dict[int, tuple[str, int, int, int]]:
    output = subprocess.run(
        ["nvidia-smi", "--id=0,2", "--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=True,
    ).stdout
    status = {}
    for index, uuid, total, used, utilization in csv.reader(output.splitlines(), skipinitialspace=True):
        index = int(index)
        if index not in GPU_INDICES or not uuid.startswith("GPU-"):
            continue
        total, used, utilization = int(total), int(used), int(utilization)
        if total <= 0 or not 0 <= used <= total or not 0 <= utilization <= 100:
            raise ValueError(f"invalid nvidia-smi readings for GPU-{index}")
        status[index] = (uuid, total, used, utilization)
    return status


def choose_gpu(args) -> tuple[int, str] | None:
    candidates = None
    for sample in range(1, args.samples + 1):
        measurements = gpu_status()
        idle = set()
        for index in GPU_INDICES:
            measurement = measurements.get(index)
            if measurement is None:
                log(f"采样 {sample}/{args.samples} | GPU-{index} 无读数")
                continue
            uuid, total, used, utilization = measurement
            free = total - used
            available = (used <= args.max_used_mib and free >= args.min_free_mib
                         and utilization <= args.max_utilization)
            log(f"采样 {sample}/{args.samples} | GPU-{index} | 显存 {used}/{total} MiB | "
                f"利用率 {utilization}% | {'空闲' if available else '忙碌'}")
            if available:
                idle.add((index, uuid))
        candidates = idle if candidates is None else candidates & idle
        if not candidates:
            return None
        if sample < args.samples:
            time.sleep(args.sample_interval)
    return min(candidates, key=lambda gpu: (measurements[gpu[0]][2], gpu[0]))


def completed(run: Path) -> bool:
    results = run / "results"
    try:
        report = json.loads((results / "report.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    return (report.get("outer_test", {}).get("status") == "completed"
            and (results / "best_checkpoint.bin").is_file()
            and (results / "best_checkpoint.config.json").is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "data_merged")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "automl_car_scheduled")
    parser.add_argument("--max-used-mib", type=int, default=1024)
    parser.add_argument("--min-free-mib", type=int, default=8192)
    parser.add_argument("--max-utilization", type=int, default=5, help="空闲时允许的最高 GPU 利用率百分比")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--sample-interval", type=float, default=2, help="空闲确认的采样间隔（秒）")
    parser.add_argument("--check-only", action="store_true", help="只读取 GPU 状态")
    parser.add_argument("training_args", nargs=argparse.REMAINDER, help="在 -- 后传入 AutoML 训练选项")
    args = parser.parse_args()
    if (args.samples < 1 or not 0 <= args.sample_interval < float("inf")
            or not 0 <= args.max_utilization <= 100 or min(args.max_used_mib, args.min_free_mib) < 0):
        parser.error("GPU 采样参数超出有效范围")

    if args.check_only:
        selected = choose_gpu(args)
        log(f"GPU-{selected[0]} 满足启动条件" if selected else "没有 GPU 满足启动条件")
        return 0

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("已有检查或训练在运行")
            return 0
        for run in sorted(output.glob("run-*"), reverse=True):
            if completed(run):
                log(f"已有完成的训练 {run / 'results'}")
                return 0

        data = args.data_dir.resolve()
        if not (data / "driving_log.csv").is_file() or not (data / "IMG").is_dir():
            parser.error(f"数据目录缺少 driving_log.csv 或 IMG/：{data}")
        selected = choose_gpu(args)
        if selected is None:
            log("没有 GPU 满足启动条件，本轮跳过")
            return 0

        index, uuid = selected
        run = output / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
        run.mkdir()
        training_args = args.training_args
        if training_args[:1] == ["--"]:
            training_args = training_args[1:]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "PYTHONIOENCODING": "utf-8",
               "CUPY_CACHE_DIR": str(output / "cupy-cache"), "MPLCONFIGDIR": str(output / "matplotlib-cache"),
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        log(f"在 GPU-{index} ({uuid}) 启动 AutoML，日志 {run / 'training.log'}")
        process = subprocess.run(
            [sys.executable, "-u", "-B", str(ROOT / "demos" / "automl_car_cuda.py"), *training_args,
             "--data-dir", str(data), "--output", str(run / "results"), "--log-file", str(run / "training.log"),
             "--device", "cuda", "--device-id", "0"],
            cwd=ROOT, env=env, pass_fds=(lock.fileno(),),
        )
        if process.returncode or not completed(run):
            log(f"训练失败（退出码 {process.returncode}），下次检查仍可启动")
            return 1
        log(f"训练完成，模型在 {run / 'results'}")
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None)
        log(f"检查失败：{detail.strip() if detail else exc}")
        raise SystemExit(1)
