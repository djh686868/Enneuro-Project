# -*- coding: utf-8 -*-
"""Distributed ResNet-18 multi-task driving tests on Car Behavioral Cloning data.

Each sample reads the center, left and right camera frames of one driving-log
row plus the recorded speed, and predicts ``steering``, ``throttle`` and
``brake``. The three camera images become nine input channels and the speed is
broadcast into one extra channel, so the model keeps a single tensor input as
required by ``eneuro.distributed.launcher.launch``.
"""

import argparse
import csv
import json
import os
import socket
import statistics
import sys
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eneuro.base import Tensor  # noqa: E402
from eneuro.base import functions as F  # noqa: E402
from eneuro.distributed.aggregator import aggregate  # noqa: E402
from eneuro.distributed.launcher import DistributedConfig, launch  # noqa: E402
from eneuro.distributed.state import install_gradients, named_state  # noqa: E402
from eneuro.nn.loss import meanSquaredError  # noqa: E402
from eneuro.nn.module import (  # noqa: E402
    BatchNorm,
    Conv2d,
    Linear,
    Module,
    ResidualBlock,
    Sequential,
)
from eneuro.nn.optim import SGD  # noqa: E402
from eneuro.profiling.distributed import benchmark_metrics, worker_loss_trace  # noqa: E402
from eneuro.train.trainer import Trainer  # noqa: E402


DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parent
    / "testdata"
    / "car_behavioral_cloning_data"
    / "data"
)
DATA_DIR = Path(os.environ.get("ENNEURO_CAR_DATA", DEFAULT_DATA_DIR))
CAMERAS = ("center", "left", "right")
TARGETS = ("steering", "throttle", "brake")
SPEED_SCALE = 30.0  # Observed speeds stay within 0-30 in this recording.


class MultiCameraDrivingDataset:
    """One driving-log row = three camera frames + speed -> three targets."""

    def __init__(self, data_dir=DEFAULT_DATA_DIR, limit=None, image_size=64):
        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(root)
        if image_size < 1:
            raise ValueError("image_size must be positive")

        rows = []
        with (root / "driving_log.csv").open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            missing = set((*CAMERAS, *TARGETS, "speed")).difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"driving_log.csv is missing columns: {sorted(missing)}")
            for row in reader:
                try:
                    targets = tuple(np.float32(row[name]) for name in TARGETS)
                    speed = np.float32(row["speed"])
                except (TypeError, ValueError):
                    continue
                if not all(np.isfinite(value) for value in (*targets, speed)):
                    continue

                paths = []
                for camera in CAMERAS:
                    reference = (row[camera] or "").strip().replace("\\", "/")
                    relative = Path(reference.removeprefix("data/"))
                    if relative.anchor or ".." in relative.parts:
                        paths = []
                        break
                    path = root / relative
                    if not path.is_file():
                        paths = []
                        break
                    paths.append(path)
                if paths:
                    rows.append((tuple(paths), targets, speed))

        if limit is not None:
            if limit < 1 or limit > len(rows):
                raise ValueError("limit must be within the steering dataset")
            rows = [rows[i] for i in np.linspace(0, len(rows) - 1, limit, dtype=int)]
        if not rows:
            raise ValueError("no valid driving samples found")

        self.samples = rows
        self.image_size = int(image_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        paths, targets, speed = self.samples[index]
        planes = []
        for path in paths:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize(
                    (self.image_size, self.image_size),
                    Image.Resampling.BILINEAR,
                )
                planes.append(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        speed_plane = np.full(
            (1, self.image_size, self.image_size),
            np.clip(speed / SPEED_SCALE, 0.0, 1.0),
            dtype=np.float32,
        )
        return np.concatenate([*planes, speed_plane], axis=0), np.asarray(targets, dtype=np.float32)


class DistributedResNet18(Module):
    """ResNet-18 over 9 camera channels + 1 speed plane with 3 outputs."""

    def __init__(self, in_channels=10, out_features=3):
        super().__init__()
        self.conv1 = Conv2d(64, kernel_size=7, stride=2, pad=3, in_channels=in_channels)
        self.bn1 = BatchNorm(64)
        self.layer1 = self._make_layer(64, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        self.layer4 = self._make_layer(256, 512, stride=2)
        self.fc = Linear(out_features, in_size=512)

    @staticmethod
    def _make_layer(in_channels, out_channels, stride):
        downsample = stride != 1 or in_channels != out_channels
        return Sequential(
            ResidualBlock(in_channels, out_channels, stride=stride, downsample=downsample),
            ResidualBlock(out_channels, out_channels, stride=1, downsample=False),
        )

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.pooling(x, kernel_size=3, stride=2, pad=1)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(F.flatten(F.global_average_pooling(x)))


def make_resnet18_model():
    np.random.seed(42)
    model = DistributedResNet18()
    # The launcher requires every parameter to exist before spawn; one forward
    # pass materializes the lazily created residual weights.
    model(Tensor(np.random.randn(1, 10, 64, 64).astype(np.float32)))
    model.cleargrads()
    return model


def make_resnet18_dataset(limit=None, data_dir=DEFAULT_DATA_DIR, image_size=64):
    return MultiCameraDrivingDataset(data_dir=data_dir, limit=limit, image_size=image_size)


def make_resnet18_optimizer(parameters):
    return SGD(parameters, lr=1e-4)


def _trainable_shapes(model):
    return {
        name: param.data.shape
        for name, param in model.named_parameters()
        if param.requires_grad
    }


@unittest.skipUnless((DATA_DIR / "driving_log.csv").is_file(), "Car dataset unavailable")
class DistributedResNet18Tests(unittest.TestCase):
    def test_real_images_speed_and_multitask_targets(self):
        dataset = make_resnet18_dataset(limit=8, data_dir=DATA_DIR, image_size=64)
        image, targets = dataset[0]
        self.assertEqual(image.shape, (10, 64, 64))
        self.assertEqual(image.dtype, np.float32)
        self.assertTrue(0 <= image[0].min() <= image[0].max() <= 1)
        self.assertEqual(targets.shape, (3,))
        # Nine channels are three distinct camera frames plus a constant speed plane.
        self.assertFalse(np.array_equal(image[0:3], image[3:6]))
        self.assertFalse(np.array_equal(image[3:6], image[6:9]))
        self.assertEqual(np.unique(image[9]).size, 1)
        self.assertAlmostEqual(float(image[9, 0, 0]), min(float(dataset.samples[0][2]) / SPEED_SCALE, 1.0), places=5)

        model = make_resnet18_model()
        self.assertTrue(all(param.data is not None for _, param in model.named_parameters()))
        prediction = model(Tensor.stack([Tensor(image)]))
        self.assertEqual(prediction.shape, (1, 3))

    def test_two_worker_matches_single_process(self):
        with tempfile.TemporaryDirectory() as directory:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            factory = partial(
                make_resnet18_dataset,
                limit=8,
                data_dir=DATA_DIR,
                image_size=64,
            )
            config = DistributedConfig(
                port=port,
                world_size=2,
                epochs=1,
                global_batch_size=4,
                shuffle=False,
                timeout_s=120,
                metrics_dir=Path(directory),
            )
            actual = launch(
                make_resnet18_model,
                factory,
                meanSquaredError,
                make_resnet18_optimizer,
                config,
            )

            dataset = factory()
            reference = make_resnet18_model()
            optimizer = make_resnet18_optimizer(reference.get_params_list())
            trainer = Trainer(reference, meanSquaredError, None)
            expected_losses = []
            for start in range(0, len(dataset), config.global_batch_size):
                global_indices = list(range(start, start + config.global_batch_size))
                parts = []
                weighted_loss = 0.0
                total_count = 0
                for rank in range(config.world_size):
                    indices = global_indices[rank::config.world_size]
                    batch = [dataset[index] for index in indices]
                    images = Tensor.stack([Tensor(image) for image, _ in batch])
                    labels = Tensor.stack([Tensor(target) for _, target in batch])
                    loss, count, gradients = trainer.compute_batch_gradients(images, labels)
                    parts.append((count, gradients))
                    weighted_loss += loss * count
                    total_count += count
                expected_losses.append(weighted_loss / total_count)
                install_gradients(reference, aggregate(parts, _trainable_shapes(reference)))
                optimizer.step()
                reference.cleargrads()

            worker_losses = [[] for _ in expected_losses]
            for rank in range(2):
                with (Path(directory) / f"worker-{rank}.jsonl").open(encoding="utf-8") as stream:
                    for line in stream:
                        record = json.loads(line)
                        if record["event"] == "compute":
                            worker_losses[record["step"]].append(
                                (record["loss"], record["sample_count"])
                            )
            for expected, parts in zip(expected_losses, worker_losses):
                self.assertEqual(len(parts), 2)
                distributed_loss = sum(loss * count for loss, count in parts) / sum(
                    count for _, count in parts
                )
                self.assertAlmostEqual(distributed_loss, expected, places=5)

            reference_state = named_state(reference)
            for name, param in reference.named_parameters():
                if not param.requires_grad:
                    # BatchNorm running statistics are not synchronized by either backend.
                    continue
                np.testing.assert_allclose(
                    actual["parameters"][name],
                    reference_state[name],
                    atol=1e-5,
                    rtol=1e-5,
                    err_msg=name,
                )


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows, loss_rows, comparisons, counts, backends, output):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; CSV files can be plotted separately")
        return

    for filename, field, ylabel in (
        ("throughput.png", "train_samples_per_second", "Training throughput (images/s)"),
        ("communication_ratio.png", "communication_ratio", "Synchronization fraction of worker step"),
    ):
        figure, axis = plt.subplots(figsize=(6.5, 4.2))
        for backend in backends:
            values = [
                statistics.mean(
                    row[field]
                    for row in rows
                    if row["backend"] == backend and row["workers"] == workers
                )
                for workers in counts
            ]
            axis.plot(counts, values, marker="o", label=backend.upper())
        axis.legend()
        axis.set_xticks(counts)
        axis.set_xlabel("Worker processes")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(output / filename, dpi=160)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4.2))
    for backend in backends:
        for workers in counts:
            steps = sorted(
                set(
                    row["step"]
                    for row in loss_rows
                    if row["backend"] == backend
                    and row["workers"] == workers
                    and row["run"] == 0
                )
            )
            means = [
                statistics.mean(
                    row["global_batch_mse"]
                    for row in loss_rows
                    if row["backend"] == backend
                    and row["workers"] == workers
                    and row["run"] == 0
                    and row["step"] == step
                )
                for step in steps
            ]
            axis.plot(steps, means, marker=".", linewidth=1.2,
                      label=f"{backend.upper()} {workers} worker(s)")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Global-batch MSE")
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "loss_curves.png", dpi=160)
    plt.close(figure)


def _summary(rows, comparisons, counts, backends):
    lines = []
    header = "| Worker 进程数 | " + " | ".join(
        f"{backend.upper()} 训练吞吐量（样本/秒）" for backend in backends
    ) + " | PS 作业耗时（秒） | Ring 作业耗时（秒） |"
    lines.append(header)
    lines.append("| ---: | " + " | ".join("---:" for _ in backends) + " | ---: | ---: |")
    for workers in counts:
        cells = []
        for backend in backends:
            values = [
                row["train_samples_per_second"]
                for row in rows
                if row["backend"] == backend and row["workers"] == workers
            ]
            cells.append(f"{statistics.mean(values):,.0f} ± {statistics.stdev(values):,.0f}"
                         if len(values) > 1 else f"{values[0]:,.0f}")
        ps_time = statistics.mean(row["job_elapsed_s"] for row in rows
                                  if row["backend"] == "ps" and row["workers"] == workers)
        ring_time = statistics.mean(row["job_elapsed_s"] for row in rows
                                    if row["backend"] == "ring" and row["workers"] == workers)
        lines.append(f"| {workers} | " + " | ".join(cells) + f" | {ps_time:.2f} | {ring_time:.2f} |")
    if comparisons:
        lines.append("")
        lines.append("两后端相同 Worker、相同重复序号的配对误差：")
        lines.append("")
        lines.append("| Worker 进程数 | 重复 | 逐步 loss 最大绝对差 | 参数最大绝对差 |")
        lines.append("| ---: | ---: | ---: | ---: |")
        for item in comparisons:
            lines.append(
                f"| {item['workers']} | {item['run']} | "
                f"{item['max_loss_abs_diff']:.3g} | {item['max_param_abs_diff']:.3g} |"
            )
    return "\n".join(lines)


def run_benchmark(args):
    dataset_size = len(
        make_resnet18_dataset(
            limit=args.samples,
            data_dir=args.data_dir,
            image_size=args.image_size,
        )
    )
    steps = args.epochs * (dataset_size // args.batch_size)
    if steps < 1:
        raise ValueError("the benchmark requires at least one full global batch")

    args.output.mkdir(parents=True, exist_ok=True)
    rows, loss_rows, comparisons = [], [], []
    for workers in args.workers:
        for repeat in range(args.repeats):
            order = list(args.backends if repeat % 2 == 0 else reversed(args.backends))
            pair = {}
            for backend in order:
                metrics_dir = args.output / backend / f"workers-{workers}-run-{repeat}"
                factory = partial(
                    make_resnet18_dataset,
                    limit=args.samples,
                    data_dir=args.data_dir,
                    image_size=args.image_size,
                )
                config = DistributedConfig(
                    backend=backend,
                    port=0,
                    world_size=workers,
                    epochs=args.epochs,
                    global_batch_size=args.batch_size,
                    shuffle=False,
                    timeout_s=args.timeout_s,
                    metrics_dir=metrics_dir,
                )
                start = time.perf_counter()
                result = launch(
                    make_resnet18_model,
                    factory,
                    meanSquaredError,
                    make_resnet18_optimizer,
                    config,
                )
                elapsed = time.perf_counter() - start
                metrics = benchmark_metrics(metrics_dir, workers)
                trace = worker_loss_trace(metrics_dir, workers)
                if result["model_version"] != steps or len(trace) != steps:
                    raise RuntimeError(
                        f"unexpected step count: {result['model_version']}/{len(trace)} != {steps}"
                    )
                samples = metrics["samples_processed"]
                pair[backend] = (trace, result["parameters"])
                rows.append({
                    "backend": backend,
                    "dataset": "car_behavioral_cloning",
                    "model": "ResNet18-multitask",
                    "inputs": "center+left+right+speed",
                    "outputs": "steering+throttle+brake",
                    "dataset_size": dataset_size,
                    "image_size": args.image_size,
                    "global_batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "workers": workers,
                    "run": repeat,
                    "steps": result["model_version"],
                    "job_elapsed_s": elapsed,
                    "job_samples_per_second": samples / elapsed,
                    **metrics,
                })
                loss_rows.extend({
                    "backend": backend,
                    "workers": workers,
                    "run": repeat,
                    "step": step,
                    "global_batch_mse": loss,
                    "sample_count": count,
                } for step, loss, count in trace)
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

            if len(args.backends) > 1 and "ps" in pair and "ring" in pair:
                ps_trace, ps_params = pair["ps"]
                ring_trace, ring_params = pair["ring"]
                comparisons.append({
                    "workers": workers,
                    "run": repeat,
                    "max_loss_abs_diff": max(
                        abs(ps[1] - ring[1]) for ps, ring in zip(ps_trace, ring_trace)
                    ),
                    "max_param_abs_diff": max(
                        float(np.max(np.abs(ps_params[name] - ring_params[name])))
                        for name in ps_params
                    ),
                })

    _write_csv(args.output / "results.csv", rows)
    _write_csv(args.output / "loss_curves.csv", loss_rows)
    if comparisons:
        _write_csv(args.output / "equivalence.csv", comparisons)
    _plot(rows, loss_rows, comparisons, args.workers, args.backends, args.output)
    summary = _summary(rows, comparisons, args.workers, args.backends)
    (args.output / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true", help="run worker scaling benchmark")
    parser.add_argument("--backends", nargs="+", choices=("ps", "ring"), default=["ps", "ring"])
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--timeout-s", type=float, default=300)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("metrics/resnet18-distributed"))
    args = parser.parse_args()
    if args.benchmark:
        import multiprocessing as mp

        mp.freeze_support()
        run_benchmark(args)
    else:
        unittest.main(argv=[__file__])
