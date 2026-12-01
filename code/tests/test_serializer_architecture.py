import json
import sys
import unittest
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eneuro.base import Config, Tensor, functions as F
from eneuro.nn import module as nn
from eneuro.utils.architecture import build_model, describe_model, from_torch_structure
from eneuro.utils.pretrained import load_weights

try:
    import torch
except ImportError:
    torch = None


class NativeArchitectureTests(unittest.TestCase):
    def test_native_architectures(self):
        models = [
            nn.LeNet(in_channels=3, num_classes=7),
            nn.MLP([9, 3], activation=F.relu),
            nn.CNNWithPooling(in_channels=2, num_classes=5),
            nn.Sequential(nn.Conv2d(3, (2, 3), in_channels=1, nobias=True),
                          nn.BatchNorm2d(3, dtype="float64"),
                          F.relu, F.Pooling((2, 3), (1, 2)), F.flatten,
                          nn.Sequential(nn.Linear(4, dtype="float16"), F.softmax)),
        ]
        for model in models:
            with self.subTest(model=type(model).__name__):
                config = describe_model(model)
                rebuilt = build_model(json.loads(json.dumps(config)))
                self.assertEqual(describe_model(rebuilt), config)
                expected, actual = {}, {}
                model._flatten_params(expected)
                rebuilt._flatten_params(actual)
                self.assertEqual(expected.keys(), actual.keys())

    def test_unknown_classes_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            build_model({"type": "os.system", "params": {}})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            describe_model(nn.Sequential(lambda x: x))

    def test_modified_builtin_head_and_convolution(self):
        model = nn.LeNet()
        model.fc3 = nn.Sequential(nn.Linear(3, nobias=True), F.softmax)
        model.conv1.stride = (1, 2)
        restored = build_model(json.loads(json.dumps(describe_model(model))), defer_weights=True)
        self.assertEqual(restored.conv1.stride, (1, 2))
        self.assertIsInstance(restored.fc3, nn.Sequential)
        self.assertEqual(restored.fc3.l0.out_size, 3)
        self.assertIsNone(restored.fc3.l0.b)

    def test_tied_native_parameters_refused(self):
        first, second = nn.Linear(3), nn.Linear(3)
        second.W = first.W
        with self.assertRaisesRegex(ValueError, "Shared"):
            describe_model(nn.Sequential(first, second))


@unittest.skipUnless(torch is not None, "PyTorch not installed")
class TorchArchitectureTests(unittest.TestCase):
    def test_named_sequence_predictions_gradients_and_native_roundtrip(self):
        tnn = torch.nn
        torch.manual_seed(179)
        source = tnn.Sequential(OrderedDict([
            ("features", tnn.Sequential(tnn.Conv2d(2, 4, 3, padding=1, groups=2),
                                        tnn.BatchNorm2d(4), tnn.ReLU(),
                                        tnn.MaxPool2d(3, 2, padding=1))),
            ("pool", tnn.AdaptiveAvgPool2d((1, 1))),
            ("flatten", tnn.Flatten()),
            ("head", tnn.Linear(4, 2)),
        ])).eval()
        source.features[1].running_mean.fill_(0.25)
        source.head.bias.requires_grad_(False)
        x = torch.randn(2, 2, 9, 10, requires_grad=True)
        expected = source(x)
        model, names = from_torch_structure(source)
        self.assertEqual(names["head.weight"], "l3/W")
        self.assertFalse(model.l3.b.requires_grad)
        config = describe_model(model)
        for target in (model, build_model(json.loads(json.dumps(config)))):
            self.assertEqual(target.pytorch_names, tuple(source._modules))
            report = load_weights(target, source.state_dict())
            self.assertIn("l0/l1/num_batches_tracked", report.loaded_keys)
            value = Tensor(x.detach().numpy(), requires_grad=True)
            with Config.test_mode():
                prediction = target(value)
                prediction.backward()
            np.testing.assert_allclose(prediction.data, expected.detach().numpy(),
                                       atol=1e-6, rtol=1e-5)
            # The regression depends on backpropagating through the imported head.
            expected_grad = torch.autograd.grad(expected.sum(), source.head.weight,
                                                retain_graph=True)[0]
            np.testing.assert_allclose(target.l3.W.grad.data, expected_grad.numpy().T,
                                       atol=1e-5, rtol=1e-5)

    def test_max_pool_negative_border_and_gradient(self):
        source = torch.nn.MaxPool2d(3, stride=1, padding=1)
        torch_x = (-torch.arange(1, 13, dtype=torch.float32)).reshape(1, 1, 3, 4)
        torch_x.requires_grad_(True)
        expected = source(torch_x)
        expected.sum().backward()
        target, _ = from_torch_structure(source)
        x = Tensor(torch_x.detach().numpy(), requires_grad=True)
        prediction = target(x)
        prediction.backward()
        np.testing.assert_array_equal(prediction.data, expected.detach().numpy())
        np.testing.assert_array_equal(x.grad.data, torch_x.grad.numpy())

    def test_unsupported_options_and_sharing(self):
        tnn = torch.nn
        layer = tnn.Linear(4, 4)
        for invalid in (tnn.Sequential(layer, layer),
                        tnn.MaxPool2d(2, ceil_mode=True), tnn.Flatten(2),
                        tnn.BatchNorm2d(2, track_running_stats=False),
                        tnn.Sequential(tnn.Conv2d(2, 2, 3, padding_mode="reflect"))):
            with self.subTest(layer=type(invalid).__name__), self.assertRaises(ValueError):
                from_torch_structure(invalid)

    def test_batch_norm_training_stats_and_eval_input_gradient(self):
        source = torch.nn.BatchNorm2d(2, momentum=0.23).double()
        target, keys = from_torch_structure(source)
        load_weights(target, source.state_dict(), key_map=keys)
        for training in (True, False):
            source.train(training)
            x = torch.randn(3, 2, 4, 5, requires_grad=True, dtype=torch.float64)
            y = source(x)
            dy = torch.randn_like(y)
            y.backward(dy)
            value = Tensor(x.detach().numpy())
            with Config.using_config("train", training):
                output = target(value)
                output.grad = Tensor(dy.numpy())
                output.backward()
            np.testing.assert_allclose(output.data, y.detach().numpy(), atol=1e-12)
            np.testing.assert_allclose(value.grad.data, x.grad.numpy(), atol=1e-12)
            np.testing.assert_allclose(target.running_var.data, source.running_var.numpy(), atol=1e-12)
            self.assertEqual(target.num_batches_tracked.data.item(), source.num_batches_tracked.item())

    def test_bfloat16_linear_promoted_to_float32(self):
        source = torch.nn.Linear(5, 2).bfloat16()
        model, names = from_torch_structure(source)
        load_weights(model, source.state_dict(), key_map=names)
        self.assertEqual(model.W.data.dtype, np.float32)
        x = torch.randn(3, 5, dtype=torch.bfloat16)
        np.testing.assert_allclose(model(Tensor(x.float().numpy())).data,
                                   source(x).detach().float().numpy(), atol=0.01, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
