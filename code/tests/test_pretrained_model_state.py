import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eneuro.base import Tensor
from eneuro.nn.module import BatchNorm, Conv2d, Deconv2d, Linear, Sequential
from eneuro.nn.optim import SGD
from eneuro.utils.model_state import load_model_state_dict, model_state_dict
from eneuro.utils.serializer import Serializer


def test_partial_transfer_preserves_head_and_optimizer_parameter():
    source = Sequential(Linear(3, in_size=2), Linear(4, in_size=3))
    target = Sequential(Linear(3), Linear(2, in_size=3))
    head_before = target.l1.W.data.copy()
    weight = target.l0.W
    optimizer = SGD(target.get_params_list())
    state = model_state_dict(source)
    with pytest.raises(ValueError, match='l1/W'):
        load_model_state_dict(target, state)
    assert target.l0.W.data is None
    report = load_model_state_dict(target, state, strict=False)
    assert report.loaded_keys == ('l0/W', 'l0/b')
    assert report.mismatched_keys == ('l1/W', 'l1/b')
    np.testing.assert_array_equal(target.l1.W.data, head_before)
    np.testing.assert_array_equal(weight.data, state['l0/W'])
    assert not np.shares_memory(weight.data, state['l0/W'])
    assert target.l0.in_size == 2
    assert any(p is weight for p in optimizer.params)
    before = weight.data.copy()
    target(Tensor(np.ones((2, 2), dtype='float32'))).backward()
    optimizer.step()
    assert np.any(weight.data != before)


def test_buffer_aliases_and_target_dtype_trainability():
    layer = BatchNorm(2, num_dims=2)
    state = {key: value.astype('float64') + 2 for key, value in model_state_dict(layer).items()}
    layer.beta.requires_grad = False
    load_model_state_dict(layer, state)
    assert layer.moving_mean is layer.running_mean.data
    assert layer.moving_var is layer.running_var.data
    np.testing.assert_array_equal(layer.moving_var, [3, 3])
    assert layer.running_var.data.dtype == np.float32
    assert not layer.running_mean.requires_grad
    assert not layer.beta.requires_grad


@pytest.mark.parametrize('layer,bad,good,channels', [
    (Conv2d(8, 3, groups=2), (8, 2, 3, 1), (8, 2, 3, 3), 4),
    (Deconv2d(8, 3), (2, 9, 3, 3), (2, 8, 3, 3), 2),
])
def test_lazy_convolution_declared_dimensions(layer, bad, good, channels):
    state = model_state_dict(layer, allow_uninitialized=True)
    assert state['W'] is None
    with pytest.raises(ValueError, match='Uninitialized parameter'):
        model_state_dict(layer)
    load_model_state_dict(layer, state)
    state['W'] = np.ones(bad)
    with pytest.raises(ValueError, match='expected shape'):
        load_model_state_dict(layer, state)
    assert layer.W.data is None
    state['W'] = np.ones(good)
    load_model_state_dict(layer, state)
    assert layer.W.data.shape == good
    assert layer.W.dtype == np.float32
    assert layer.in_channels == channels


def test_conflicting_tied_parameters_and_external_diagnostics():
    layer = Linear(3, in_size=2)
    model = Sequential(layer, layer)
    state = model_state_dict(model)
    state['l1/b'] = np.ones(3)
    with pytest.raises(ValueError, match='shared parameter'):
        load_model_state_dict(model, state)
    np.testing.assert_array_equal(layer.b.data, 0)
    report = load_model_state_dict(model, {}, strict=False, unexpected_keys=('head.weight',),
                                   ignored_keys=('bn.num_batches_tracked',))
    assert set(report.missing_keys) == set(state)
    assert report.unexpected_keys == ('head.weight',)
    assert report.ignored_keys == ('bn.num_batches_tracked',)


def test_native_package_reconstruction_preserves_per_tensor_dtype(tmp_path):
    model = Sequential(Linear(3, in_size=2))
    model.l0.W.data = model.l0.W.data.astype('float64')
    model.l0.b.data = model.l0.b.data.astype('float16')
    path = tmp_path / 'mixed.npz'
    Serializer.save(model, path)
    restored = Serializer.load_model(path)
    assert restored.l0.W.dtype == np.float64
    assert restored.l0.b.dtype == np.float16
    np.testing.assert_array_equal(restored.l0.W.data, model.l0.W.data)
    target = Sequential(Linear(3, in_size=2))
    Serializer.load(target, path)
    assert target.l0.W.dtype == target.l0.b.dtype == np.float32
