"""Cross-framework fixtures for named tensors and transfer learning."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eneuro.base import Tensor
from eneuro.nn.module import BatchNorm2d, Conv2d, Deconv2d, Linear, Sequential
from eneuro.nn.optim import SGD
from eneuro.utils.pretrained import load_weights, save_weights


def test_transfer_skips_new_head_and_reports_exact_external_keys():
    target = Sequential(Linear(3), Linear(5, in_size=3))
    source = {
        "module.0.weight": np.arange(12, dtype=np.float32).reshape(3, 4),
        "module.0.bias": np.arange(3, dtype=np.float32),
        "head.weight": np.ones((2, 3), dtype=np.float32),
        "head.bias": np.ones(2, dtype=np.float32),
        "unused": np.array(0),
    }
    mapping = {"head.weight": "l1/W", "head.bias": "l1/b"}
    with pytest.raises(ValueError, match="mismatch"):
        load_weights(target, source, key_map=mapping)
    assert target.l0.W.data is None
    head = target.l1.W.data.copy()
    optimizer = SGD(target.get_params_list(), lr=0.1)
    report = load_weights(target, source, key_map=mapping, strict=False)
    assert report.unexpected_keys == ("unused",)
    assert report.mismatched_keys == ("l1/W", "l1/b")
    assert report.loaded_keys == ("l0/W", "l0/b")
    assert target.l0.in_size == 4
    np.testing.assert_array_equal(target.l1.W.data, head)
    assert target.l0.W.data.flags.c_contiguous
    # An optimizer constructed before import must update the transferred weights.
    pretrained = target.l0.W.data.copy()
    prediction = target(Tensor(np.ones((2, 4), dtype=np.float32)))
    prediction.backward()
    optimizer.step()
    assert not np.array_equal(target.l0.W.data, pretrained)
    np.testing.assert_array_equal(source["module.0.weight"], pretrained.T)


def test_keras_conv_and_normalization_names():
    target = Sequential(Conv2d(3, kernel_size=2), BatchNorm2d(3))
    kernel = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3)
    state = {"conv/kernel:0": kernel, "conv/bias:0": np.arange(3),
             "1/gamma:0": np.arange(3), "1/beta:0": np.arange(3),
             "1/moving_mean:0": np.arange(3), "1/moving_variance:0": np.arange(3)}
    report = load_weights(target, state, layout="keras",
                          key_map={"conv/kernel:0": "l0/W", "conv/bias:0": "l0/b"})
    assert len(report.loaded_keys) == 6
    np.testing.assert_array_equal(target.l0.W.data, kernel.transpose(3, 2, 0, 1))
    np.testing.assert_array_equal(target.l1.running_var.data, np.arange(3))


def test_keras_transposed_convolution_and_square_dense():
    kernel = np.arange(24, dtype=np.float32).reshape(2, 2, 3, 2)
    target = Deconv2d(3, kernel_size=2, nobias=True)
    load_weights(target, {"kernel": kernel}, layout="keras")
    np.testing.assert_array_equal(target.W.data, kernel.transpose(3, 2, 0, 1))
    linear = Linear(3, nobias=True)
    dense_kernel = np.arange(9, dtype=np.float32).reshape(3, 3)
    load_weights(linear, {"kernel": dense_kernel}, layout="keras")
    np.testing.assert_array_equal(linear.W.data, dense_kernel)


@pytest.mark.parametrize("extension", ["pt", "safetensors"])
def test_real_framework_files_match_forward_and_load_back_in_torch(tmp_path, extension):
    torch = pytest.importorskip("torch")
    source = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 2))
    state = source.state_dict()
    file = tmp_path / f"source.{extension}"
    if extension == "safetensors":
        safe_torch = pytest.importorskip("safetensors.torch")
        safe_torch.save_file(state, str(file))
    else:
        torch.save({"model_state_dict": state, "epoch": 4}, file)
    target = Sequential(Linear(3), Linear(2))
    load_weights(target, file)
    inputs = np.arange(12, dtype=np.float32).reshape(4, 3)
    expected = source(torch.from_numpy(inputs)).detach().numpy()
    np.testing.assert_allclose(target(Tensor(inputs)).data, expected, rtol=1e-5, atol=1e-6)
    exported = tmp_path / f"exported.{extension}"
    save_weights(target, exported)
    if extension == "safetensors":
        restored = safe_torch.load_file(str(exported))
    else:
        restored = torch.load(exported, weights_only=True)
    source.load_state_dict(restored, strict=True)
    for key, tensor in state.items():
        torch.testing.assert_close(tensor, restored[key], rtol=0, atol=0)


def test_torch_bn_buffers_and_legacy_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    src = torch.nn.Sequential(torch.nn.Conv2d(4, 6, 3, groups=2), torch.nn.BatchNorm2d(6))
    src[1].running_mean.fill_(2)
    path = tmp_path / "weights.pth"
    torch.save(src.state_dict(), path, _use_new_zipfile_serialization=False)
    target = Sequential(Conv2d(6, 3, groups=2), BatchNorm2d(6))
    report = load_weights(target, path)
    assert report.ignored_keys == ("1.num_batches_tracked",)
    assert target.l0.in_channels == 4
    np.testing.assert_array_equal(target.l0.W.data, src[0].weight.detach().numpy())
    np.testing.assert_array_equal(target.l1.running_mean.data, np.full(6, 2))
    exported = tmp_path / "exported.pth"
    save_weights(target, exported)
    restored = torch.load(exported, weights_only=True)
    assert restored["1.num_batches_tracked"].shape == ()
    src.load_state_dict(restored)


def test_real_bfloat16_safetensors(tmp_path):
    torch = pytest.importorskip("torch")
    safe_torch = pytest.importorskip("safetensors.torch")
    source = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    path = tmp_path / "bf16.safetensors"
    safe_torch.save_file({"weight": source}, str(path))
    model = Linear(2, nobias=True)
    load_weights(model, path)
    np.testing.assert_array_equal(model.W.data, source.float().numpy().T)
    assert model.W.data.dtype == np.float32


def test_torchscript_files_are_not_tensor_checkpoints(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "script.pt"
    torch.jit.save(torch.jit.script(torch.nn.Linear(3, 2)), str(path))
    target = Linear(2)
    with pytest.raises(ValueError, match="TorchScript"):
        load_weights(target, path)
    assert target.W.data is None


def test_named_sequential_exports_original_paths(tmp_path):
    from collections import OrderedDict
    from eneuro.utils.architecture import build_model, describe_model, from_torch_structure

    torch = pytest.importorskip("torch")
    source = torch.nn.Sequential(OrderedDict([
        ("hidden", torch.nn.Linear(3, 2)),
        ("norm", torch.nn.BatchNorm2d(2)),
    ]))
    converted, mapping = from_torch_structure(source)
    load_weights(converted, source.state_dict(), key_map=mapping)
    rebuilt = build_model(describe_model(converted))
    load_weights(rebuilt, source.state_dict())
    path = tmp_path / "updated.pt"
    save_weights(rebuilt, path)
    source.load_state_dict(torch.load(path, weights_only=True), strict=True)
