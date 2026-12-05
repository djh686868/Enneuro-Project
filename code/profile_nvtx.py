"""Capture and verify an Nsight Systems trace of EnNeuro CUDA training and inference."""

import argparse
from contextlib import closing
from datetime import datetime
import os
from pathlib import Path
import sqlite3
import subprocess
import sys


def run_workload(args):
    os.environ["ENEURO_NVTX"] = "1"
    os.environ.setdefault("CUPY_CACHE_DIR", str(args.output.parent / ".cupy-cache"))

    import cupy as cp
    import numpy as np

    from eneuro._nvtx import NVTX, nvtx_range
    from eneuro.base import Config, Tensor
    from eneuro.base.cuda.dispatch import set_backend
    from eneuro.base.functions import flatten, relu
    from eneuro.data import DataLoader
    from eneuro.nn.loss import softmaxCrossEntropy
    from eneuro.nn.module import Conv2d, Linear, Sequential
    from eneuro.nn.optim import SGD
    from eneuro.train import Evaluator, Trainer

    backend = NVTX(enabled=True).backend
    if backend is None:
        raise RuntimeError("No NVTX provider is available. Install nvtx or use CuPy with NVTX support.")

    with nvtx_range("smoke/setup"):
        set_backend(args.backend)
        cp.cuda.Device(args.device_id).use()
        np.random.seed(7)
        rng = np.random.default_rng(7)
        inputs = rng.standard_normal((args.batch_size * args.batches, 3, 16, 16), dtype=np.float32)
        labels = (inputs[:, 0].mean(axis=(1, 2)) > 0).astype(np.int64)
        training = DataLoader(list(zip(inputs, labels)), batch_size=args.batch_size, num_workers=args.workers)
        validation = DataLoader(list(zip(inputs[:args.batch_size], labels[:args.batch_size])),
                                batch_size=args.batch_size)
        model = Sequential(Conv2d(8, 3, pad=1, in_channels=3), relu, flatten,
                           Linear(2, in_size=8 * 16 * 16))
        optimizer = SGD(model.get_params_list(), lr=0.01)

    Trainer(model, softmaxCrossEntropy, optimizer).fit(
        training, validation, epochs=args.epochs, batch_size=args.batch_size,
        device="cuda", verbose=False,
    )
    loss, _ = Evaluator(model, softmaxCrossEntropy).evaluate(
        validation, batch_size=args.batch_size, device="cuda", verbose=False,
    )
    with nvtx_range("smoke/inference"), Config.using_config("train", False), Config.using_config(
        "enable_backprop", False
    ):
        predictions = model(Tensor(inputs[:1]).to("cuda")).to("cpu").data
    if not np.isfinite(predictions).all() or not np.isfinite(float(loss)):
        raise RuntimeError("The smoke workload produced non-finite results.")
    print(f"EnNeuro CUDA workload finished (CUDA backend {args.backend}, NVTX provider {backend}).", flush=True)


def verify_trace(database, backend, workers):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as trace:
        tables = {name for (name,) in trace.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_KERNEL",
                    "CUPTI_ACTIVITY_KIND_MEMCPY", "ENUM_CUDA_MEMCPY_OPER"}
        if missing := required - tables:
            raise RuntimeError("Trace is missing tables: " + ", ".join(sorted(missing)))

        threads_by_range = {}
        for name, thread in trace.execute("""
            SELECT DISTINCT COALESCE(event.text, string.value), event.globalTid
            FROM NVTX_EVENTS AS event LEFT JOIN StringIds AS string ON event.textId = string.id
            WHERE event.end > event.start
        """):
            threads_by_range.setdefault(name, set()).add(thread)
        expected = {
            "fit", "train", "validation", "data_wait", "transfer", "forward", "loss",
            "backward", "optimizer", "eval/run", "smoke/inference", "nn/forward:Conv2d",
            "autograd/backward", "cuda/copy/H2D", "cuda/copy/D2H",
        }
        if backend == "rawmodule":
            expected.add("cuda/rawmodule/relu_f32")
        if workers:
            expected.update(("data/prefetch_wait", "data/load_batch"))
        if missing := expected - threads_by_range.keys():
            raise RuntimeError("Trace is missing NVTX ranges: " + ", ".join(sorted(missing)))

        if workers and not (threads_by_range["data/load_batch"] - threads_by_range["data/prefetch_wait"]):
            raise RuntimeError("Trace is missing DataLoader batch loading on a separate worker thread")

        (kernels,) = trace.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        copies = dict(trace.execute("""
            SELECT kind.name, COUNT(*)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY AS copy
            JOIN ENUM_CUDA_MEMCPY_OPER AS kind ON copy.copyKind = kind.id
            GROUP BY kind.name
        """))
        h2d = copies.get("CUDA_MEMCPY_KIND_HTOD", 0)
        d2h = copies.get("CUDA_MEMCPY_KIND_DTOH", 0)
        if not (kernels and h2d and d2h):
            raise RuntimeError(f"Expected GPU kernels and both copy directions, got {kernels=}, {h2d=}, {d2h=}")
        if backend == "rawmodule":
            raw_kernel = trace.execute("""
                SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL AS kernel
                JOIN StringIds AS string ON kernel.shortName = string.id
                WHERE string.value = 'relu_f32' LIMIT 1
            """).fetchone()
            if raw_kernel is None:
                raise RuntimeError("Trace is missing the RawModule relu_f32 GPU kernel")
        window_ns, kernel_ns = last_training_epoch_kernel_time(trace)

    print(f"Verified {len(expected)} EnNeuro NVTX ranges, {kernels} GPU kernels, "
          f"{h2d} H2D and {d2h} D2H CUDA copies.")
    print(f"Last train range: {window_ns / 1e6:.2f} ms, "
          f"kernel-active {kernel_ns / 1e6:.2f} ms ({kernel_ns / window_ns:.1%}).")


def last_training_epoch_kernel_time(trace):
    start, end = trace.execute("""
        SELECT event.start, event.end
        FROM NVTX_EVENTS AS event LEFT JOIN StringIds AS string ON event.textId = string.id
        WHERE COALESCE(event.text, string.value) = 'train' AND event.end > event.start
        ORDER BY event.start DESC LIMIT 1
    """).fetchone()
    intervals = trace.execute("""
        SELECT MAX(start, ?), MIN(end, ?) FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE end > ? AND start < ? ORDER BY start
    """, (start, end, start, end))
    kernel_ns, covered_until = 0, start
    for kernel_start, kernel_end in intervals:
        kernel_ns += max(0, kernel_end - max(kernel_start, covered_until))
        covered_until = max(covered_until, kernel_end)
    return end - start, kernel_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path("tmp", "nsight-nvtx", f"trace_{datetime.now():%Y%m%d_%H%M%S_%f}")
    parser.add_argument("--output", type=Path, default=default_output, help="report path without extension")
    parser.add_argument("--device-id", type=int, default=0, help="CuPy logical device index")
    parser.add_argument("--backend", choices=("cupy", "rawmodule"), default="cupy", help="EnNeuro CUDA backend")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=8, help="training batches per epoch")
    parser.add_argument("--workers", type=int, default=0, help="training DataLoader prefetch threads")
    parser.add_argument("--workload-only", action="store_true", help="run CUDA workload without Nsight Systems")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.batches) < 1 or min(args.device_id, args.workers) < 0:
        parser.error("epochs, batch size and batches must be positive; device ID and workers must be nonnegative")
    args.output = args.output.resolve()
    args.output.parent.mkdir(exist_ok=True, parents=True)

    if args.workload_only:
        run_workload(args)
        return

    from eneuro.profiling.nsight import discover_nsight

    nsys = discover_nsight()["nsys"]
    if nsys is None:
        parser.error("Nsight Systems CLI (nsys) was not found. Add its executable directory to PATH.")
    app = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--workload-only", "--output", str(args.output)]
    subprocess.run([
        nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
        "--export=sqlite", f"--output={args.output}", *app,
    ], check=True)
    report = Path(f"{args.output}.nsys-rep")
    if not report.is_file():
        raise RuntimeError(f"Nsight did not produce {report}")
    verify_trace(Path(f"{args.output}.sqlite"), args.backend, args.workers)
    print(f"Nsight Systems report: {report}")


if __name__ == "__main__":
    main()
