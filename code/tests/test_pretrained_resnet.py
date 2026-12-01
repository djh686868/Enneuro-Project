"""Parity with the trained steering model shipped in the repository."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))

from eneuro.base import Config, Tensor
from eneuro.utils.serializer import Serializer


def test_donkey_resnet_checkpoint_predictions_survive_conversion_and_archive(tmp_path):
    torch = pytest.importorskip('torch')
    example = ROOT / 'tests' / 'test_donkey'
    checkpoint = example / 'results' / 'model_pytorch.pt'
    if not checkpoint.is_file():
        pytest.skip('Repository steering checkpoint is unavailable')
    with checkpoint.open('rb') as stream:
        if stream.read(8) == b'version ':
            pytest.skip('Fetch repository checkpoint with Git LFS')

    source_cls = runpy.run_path(str(example / 'train_pytorch.py'))['ResNet18AutoDrive']
    source = source_cls().eval()
    source.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    inputs = np.random.default_rng(42).random((2, 3, 31, 37), dtype=np.float32)
    with torch.no_grad():
        expected = source(torch.from_numpy(inputs)).numpy()

    converted = Serializer.from_pytorch(source)
    with Config.test_mode(), Config.no_grad():
        actual = converted(Tensor(inputs)).data
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    converted.fc.W.data.fill(0)
    report = Serializer.load_weights(converted, checkpoint)
    assert 'fc/W' in report.loaded_keys
    assert 'bn1/num_batches_tracked' in report.loaded_keys
    archive = tmp_path / 'steering.npz'
    Serializer.save(converted, archive)
    restored = Serializer.load_model(archive)
    assert restored.bn1.num_batches_tracked.data.item() == source.bn1.num_batches_tracked.item()
    with Config.test_mode(), Config.no_grad():
        reloaded = restored(Tensor(inputs)).data
    np.testing.assert_array_equal(reloaded, actual)
