import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eneuro.base import Tensor
from eneuro.nn import Linear, Module, Sequential
from eneuro.nn.optim import SGD
from eneuro.utils import Serializer


def test_lazy_roundtrip_and_independent_trainability(tmp_path):
    model = Sequential(Linear(3), Linear(2, in_size=3))
    model.l1.W.requires_grad = False
    path = tmp_path / "nested" / "model.npz"
    Serializer.save(model, path)
    rebuilt = Serializer.load_model(path)
    assert rebuilt.l0.W.data is None
    assert not rebuilt.l1.W.requires_grad
    inputs = Tensor(np.ones((2, 3), dtype=np.float32))
    assert rebuilt(inputs).shape == (2, 2)
    target = Sequential(Linear(3), Linear(2, in_size=3))
    Serializer.load_weights(target, path)
    assert target.l1.W.requires_grad
    np.testing.assert_array_equal(target.l1.W.data, model.l1.W.data)


def test_interrupted_save_preserves_package(tmp_path, monkeypatch):
    model = Linear(3, in_size=4)
    path = tmp_path / "saved.npz"
    Serializer.save(model, path)
    def fail(handle, **arrays):
        handle.write(b"partial zip file")
        raise OSError("disk full")
    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        Serializer.save(model, path)
    np.testing.assert_array_equal(Serializer.load_model(path).W.data, model.W.data)
    assert tuple(tmp_path.iterdir()) == (path,)


def test_replace_saved_sequential_head_for_transfer(tmp_path):
    model = Sequential(Linear(4, in_size=3), Linear(2, in_size=4))
    model.l1 = Linear(7, in_size=4)
    model.l1.b = None
    x = Tensor(np.ones((2, 3), dtype=np.float32))
    assert model(x).shape == (2, 7)
    assert len(model.get_params_list()) == 3
    path = tmp_path / "head.npz"
    Serializer.save(model, path)
    restored = Serializer.load_model(path)
    np.testing.assert_array_equal(restored(x).data, model(x).data)


def test_custom_forward_factory_and_partial_transfer(tmp_path):
    class MyModel(Module):
        def __init__(self, classes=2):
            super().__init__()
            self.feature = Linear(3, in_size=3)
            self.head = Linear(classes, in_size=3)

        def forward(self, x):
            return self.head(self.feature(x) + x)

    path = tmp_path / "custom.npz"
    model = MyModel()
    Serializer.save(model, path)
    with pytest.raises(ValueError, match="model_factory"):
        Serializer.load_model(path)
    rebuilt = Serializer.load_model(path, model_factory=MyModel)
    x = Tensor(np.ones((1, 3), dtype=np.float32))
    np.testing.assert_array_equal(rebuilt(x).data, model(x).data)
    target = MyModel(classes=4)
    report = Serializer.load_weights(target, path, strict=False)
    assert report.mismatched_keys == ("head/W", "head/b")
    assert report.loaded_keys == ("feature/W", "feature/b")


def test_legacy_model_sidecar_and_checkpoint(tmp_path):
    model = Sequential(Linear(2, in_size=4))
    config = {"layers": [{"type": "Linear", "params": {"out_size": 2}}]}
    path = tmp_path / "old.json"
    Serializer.save(model, path, model_config=config)
    with path.open(encoding="utf-8") as handle:
        old = json.load(handle)
    del old["model_config"]
    path.write_text(json.dumps(old), encoding="utf-8")
    np.testing.assert_array_equal(Serializer.load_model(path).l0.W.data, model.l0.W.data)
    # Older save calls also allowed a JSON payload with an arbitrary extension.
    disguised = tmp_path / "old.pt"
    path.rename(disguised)
    restored = Sequential(Linear(2))
    Serializer.load(restored, disguised)
    np.testing.assert_array_equal(restored.l0.W.data, model.l0.W.data)
    for ext in ("json", "pkl"):
        checkpoint = tmp_path / f"training.{ext}"
        optim = SGD(model.params(), lr=0.125)
        Serializer.save_checkpoint(model, optim, 4, checkpoint)
        target_optim = SGD(restored.params())
        assert Serializer.load_checkpoint(checkpoint, restored, target_optim) == 4
        assert target_optim._state["lr"] == optim._state["lr"]


def test_real_keras_mlp_with_frozen_layer_and_native_roundtrip(tmp_path):
    keras = pytest.importorskip("keras")
    source = keras.Sequential([
        keras.Input((5,)),
        keras.layers.Dense(7, activation="relu", trainable=False),
        keras.layers.Dense(2, activation="softmax", use_bias=False),
    ])
    x = np.random.default_rng(73).normal(size=(4, 5)).astype("float32")
    expected = keras.ops.convert_to_numpy(source(x))
    model = Serializer.from_keras(source)
    path = tmp_path / "keras.npz"
    Serializer.save(model, path)
    for candidate in (model, Serializer.load_model(path)):
        np.testing.assert_allclose(candidate(Tensor(x)).data, expected, atol=1e-6)
        assert not candidate.l0.W.requires_grad
        assert candidate.l2.W.requires_grad
