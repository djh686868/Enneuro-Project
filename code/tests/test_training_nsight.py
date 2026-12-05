import builtins
from contextlib import contextmanager
from pathlib import Path
import sys
from types import ModuleType

import pytest

from eneuro.profiling import nsight


def test_nvtx_is_lazy_and_balances_ranges_on_error(monkeypatch):
    events = []
    provider = ModuleType("nvtx")

    @contextmanager
    def annotate(name, *, domain):
        events.append(("start", domain, name))
        try:
            yield
        finally:
            events.append(("stop", domain, name))

    provider.annotate = annotate
    monkeypatch.setitem(sys.modules, "nvtx", provider)

    disabled = nsight.NVTX()
    with disabled.range("forward"):
        pass
    assert disabled.backend is None
    assert "_provider" not in vars(disabled)

    enabled = nsight.NVTX(enabled=True)
    with pytest.raises(RuntimeError), enabled.range("forward"):
        raise RuntimeError("failed forward pass")
    assert enabled.backend == "nvtx"
    assert enabled.domain == "eneuro"
    assert events == [("start", "eneuro", "forward"), ("stop", "eneuro", "forward")]


def test_nvtx_ignores_optional_provider_initialization_errors(monkeypatch):
    original_import = builtins.__import__

    def fail_optional_import(name, *args, **kwargs):
        if name in {"nvtx", "cupy.cuda"}:
            raise RuntimeError("initialization failure")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_optional_import)
    markers = nsight.NVTX(enabled=True)
    with markers.range("forward"):
        assert markers.backend is None


@pytest.mark.parametrize("batch_every", [0, 2])
def test_trainer_nvtx_ranges_cover_unsampled_batches(monkeypatch, batch_every):
    import numpy as np

    from eneuro import _nvtx
    from eneuro.base import Tensor
    from eneuro.data import DataLoader
    from eneuro.nn.loss import softmaxCrossEntropy
    from eneuro.nn.module import Linear, Sequential
    from eneuro.nn.optim import SGD
    from eneuro.train import Trainer

    stack = []
    events = []
    provider = ModuleType("nvtx")

    @contextmanager
    def annotate(name, *, domain):
        assert domain == "eneuro"
        stack.append(name)
        events.append(tuple(stack))
        try:
            yield
        finally:
            assert stack.pop() == name

    provider.annotate = annotate
    monkeypatch.setitem(sys.modules, "nvtx", provider)
    monkeypatch.setattr(_nvtx, "_PROCESS_NVTX", None)

    inputs = np.arange(8, dtype=np.float32).reshape(4, 2)
    dataset = list(zip(inputs, [0, 1, 1, 0]))
    model = Sequential(Linear(2))
    model(Tensor(inputs[:1]))
    assert not events

    trainer = Trainer(model, softmaxCrossEntropy, SGD(model.get_params_list(), lr=0.01))
    trainer.fit(DataLoader(dataset, batch_size=2), DataLoader(dataset, batch_size=4),
                epochs=1, batch_size=2, verbose=False,
                profiling={"nvtx": True, "system_metrics": False, "batch_every": batch_every})

    assert events.count(("fit", "train", "forward")) == 2
    assert events.count(("fit", "train", "backward", "autograd/backward")) == 2
    assert events.count(("fit", "train", "optimizer", "nn/optimizer:SGD")) == 2
    assert ("fit", "validation", "validation_forward") in events
    assert ("fit", "train", "forward", "nn/forward:Sequential", "nn/forward:Linear") in events
    assert not stack
    assert not _nvtx.nvtx_enabled()
    if batch_every:
        assert trainer.profile_report["timings"]["forward"]["wall_ms"]["count"] == 1
    else:
        assert "forward" not in trainer.profile_report["timings"]


def test_nsight_plans_preserve_paths_and_training_arguments(monkeypatch):
    monkeypatch.setattr(nsight, "_find_nsight_executable", lambda name: f"path with space/{name}")
    target = ["python", "train.py", "--dataset", "path with space/data"]
    systems = nsight.nsight_command("nsys", target, output=Path("trace run"), capture_cuda=True)
    assert systems == [
        "path with space/nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
        "--cpuctxsw=none", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
        "--output=trace run", *target,
    ]

    stats = nsight.nsight_command("nsys_stats", report=Path("trace run.nsys-rep"))
    assert stats[:3] == ["path with space/nsys", "stats", "--report"]
    assert {"cuda_gpu_kern_sum", "nvtx_sum"} <= set(stats[3].split(","))
    assert stats[4:] == ["--format", "csv", "--output", "-", "trace run.nsys-rep"]

    compute = nsight.nsight_command(
        "ncu", target, output="kernel report", nvtx_include="eneuro@forward/", launch_count=2,
    )
    assert compute == [
        "path with space/ncu", "--nvtx", "--nvtx-include", "eneuro@forward/",
        "--launch-count", "2", "--export", "kernel report", *target,
    ]
    with pytest.raises(ValueError, match="one file prefix"):
        nsight.nsight_command("nsys_stats", report="run.nsys-rep", output="safe-prefix,@command")


def test_windows_nsight_discovery_sorts_installed_versions(monkeypatch, tmp_path):
    monkeypatch.delenv("ProgramW6432", raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    for version in ("2025.9", "2025.10"):
        system = tmp_path / "NVIDIA Corporation" / f"Nsight Systems {version}"
        executable = system / "target-windows-x64" / "nsys.exe"
        executable.parent.mkdir(parents=True)
        executable.touch()
    assert nsight._windows_nsight_executable("nsys") == str(executable)
    assert nsight._windows_nsight_executable("ncu") is None
