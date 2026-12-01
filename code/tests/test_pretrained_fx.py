"""Regression coverage for functional CNN operations in PyTorch FX conversion."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from eneuro.base import Tensor
from eneuro.utils.serializer import Serializer


def test_repository_lenet_functional_pools_and_gradients(tmp_path):
    torch = pytest.importorskip("torch")
    lenet = runpy.run_path(str(CODE / "tests" / "test_lenet_pytorch.py"))["LeNetPyTorch"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(87)
        source = lenet().eval()
    native = Serializer.from_pytorch(source)
    path = tmp_path / "lenet.npz"
    Serializer.save(native, path)
    restored = Serializer.load_model(path)
    sample = np.random.default_rng(42).random((2, 1, 28, 28), dtype=np.float32)
    expected = source(torch.from_numpy(sample))
    expected.sum().backward()
    prediction = restored(Tensor(sample))
    np.testing.assert_allclose(prediction.data, expected.detach().numpy(), atol=1e-6, rtol=1e-5)
    prediction.backward()
    np.testing.assert_allclose(restored.conv1.W.grad.data, source.conv1.weight.grad.numpy(),
                               atol=1e-6, rtol=1e-4)
    assert not source.training


def test_rejects_mode_specific_forward_without_changing_source():
    torch = pytest.importorskip("torch")

    class Branched(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x) if self.training else torch.sigmoid(x)

    model = Branched().eval()
    with pytest.raises(ValueError, match="train and eval"):
        Serializer.from_pytorch(model)
    assert not model.training


def test_rejects_unsupported_functional_pool_options():
    torch = pytest.importorskip("torch")

    class DilatedPool(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.max_pool2d(x, 3, dilation=2)

    with pytest.raises(ValueError, match="dilation"):
        Serializer.from_pytorch(DilatedPool())


def test_rejects_batch_size_used_as_tensor():
    torch = pytest.importorskip("torch")

    class BatchSize(torch.nn.Module):
        def forward(self, x):
            return x + x.size(0)

    with pytest.raises(ValueError, match="Expected a tensor"):
        Serializer.from_pytorch(BatchSize())
