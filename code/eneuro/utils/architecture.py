"""Portable descriptions of the built-in EnNeuro architectures.

The decoder only constructs explicitly supported classes and operations. Configs
contain JSON data, so loading an architecture never imports user-provided names.
"""

import json

import numpy as np

from ..base import functions as F
from ..base.core import Config, Function
from ..base.parameter import Parameter
from ..nn import module as nn


class _MaxPoolPad(Function):
    """PyTorch pads floating point max-pooling inputs with negative infinity."""

    def __init__(self, pad):
        super().__init__()
        self.pad = F.pair(pad)

    def forward(self, x):
        ph, pw = self.pad
        return F.get_array_module(x).pad(
            x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=-np.inf
        )

    def backward(self, gy):
        h, w = self.inputs[0].shape[-2:]
        ph, pw = self.pad
        return gy[:, :, ph:ph + h, pw:pw + w]


class TorchMaxPool2d(nn.Layer):
    def __init__(self, kernel_size, stride, pad):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad = pad

    def forward(self, x):
        if any(F.pair(self.pad)):
            x = _MaxPoolPad(self.pad)(x)
        return F.pooling(x, self.kernel_size, self.stride)


class _EvalBatchNorm(Function):
    """Use fixed statistics and reduce the affine gradients over N, H and W."""

    def __init__(self, mean, var, eps):
        super().__init__()
        self.mean = mean.reshape(1, -1, 1, 1)
        self.inv_std = (1 / F.get_array_module(var).sqrt(var + eps)).reshape(1, -1, 1, 1)

    def forward(self, x, gamma, beta):
        self.normalized = (x - self.mean) * self.inv_std
        self.scale = gamma.reshape(1, -1, 1, 1) * self.inv_std
        return self.normalized * gamma.reshape(1, -1, 1, 1) + beta.reshape(1, -1, 1, 1)

    def backward(self, gradient):
        gy = gradient.data
        axes = (0, 2, 3)
        return (F.as_Tensor(gy * self.scale), F.as_Tensor((gy * self.normalized).sum(axis=axes)),
                F.as_Tensor(gy.sum(axis=axes)))


class TorchBatchNorm2d(nn.BatchNorm2d):
    """Use the PyTorch running variance estimator during transfer training."""

    def __init__(self, out_channels, momentum=0.9, eps=1e-5, dtype="float32"):
        super().__init__(out_channels, momentum, eps, dtype)
        self.num_batches_tracked = Parameter(np.array(0, dtype=np.int64), name="num_batches_tracked")
        self.num_batches_tracked.requires_grad = False

    def forward(self, x):
        x = x.to(self.device)
        if not Config.train:
            op = _EvalBatchNorm(self.running_mean.data, self.running_var.data, self.eps)
            return op(x, self.gamma, self.beta)
        count = x.shape[0] * x.shape[2] * x.shape[3]
        if count <= 1:
            raise ValueError("BatchNorm2d training requires multiple values per channel")
        op = F.BatchNorm2d(self.running_mean, self.running_var, self.momentum, self.eps)
        output = op(x, self.gamma, self.beta)
        # The native op uses the biased variance for both normalization and
        # running statistics. PyTorch uses Bessel's correction only for the latter.
        self.running_var.data += op.var.reshape(-1) * ((1 - self.momentum) / (count - 1))
        self.num_batches_tracked.data += 1
        return output


def _identity(x):
    return x


_FUNCTIONS = {
    "ReLU": F.relu,
    "Sigmoid": F.sigmoid,
    "Flatten": F.flatten,
    "GlobalAveragePooling": F.global_average_pooling,
    "Identity": _identity,
    "SoftmaxFunction": F.softmax,
}

# Constructor fields that the corresponding instance stores under the same name.
_CONV_FIELDS = ("out_channels", "kernel_size", "stride", "pad", "in_channels",
                "visualize", "dilation")
_FIELDS = {
    nn.Linear: ("in_size", "out_size"),
    nn.Conv2d: _CONV_FIELDS + ("groups", "depthwise"),
    nn.Deconv2d: _CONV_FIELDS,
    nn.BatchNorm: ("num_features", "num_dims", "eps", "momentum"),
    nn.BatchNorm2d: ("out_channels", "eps", "momentum"),
    TorchBatchNorm2d: ("out_channels", "eps", "momentum"),
    F.Pooling: ("kernel_size", "stride", "pad", "visualize", "backend"),
    F.AveragePooling: ("kernel_size", "stride", "pad"),
    F.Softmax: ("axis",),
    TorchMaxPool2d: ("kernel_size", "stride", "pad"),
}
_CLASSES = {
    cls.__name__: cls for cls in
    (*_FIELDS, nn.LeNet, nn.AlexNet, nn.ResNet18, nn.VGG, nn.CNNWithPooling,
     nn.MLP, nn.ResidualBlock, nn.FusedConvReLU, nn.FusedConvBNReLU)
}


def _config(kind, **params):
    return {"type": kind, "params": params}


def describe_model(model):
    """Return a JSON-compatible config for a supported model or layer."""
    seen = set()

    def check(layer):
        if "forward" in vars(layer):
            raise ValueError("Cannot serialize an instance-specific forward method")
        for name in layer._params:
            value = getattr(layer, name)
            if value is None:
                continue
            if id(value) in seen:
                raise ValueError(f"Shared native layer or parameter at {name!r}")
            seen.add(id(value))
            if isinstance(value, nn.Layer):
                check(value)

    if isinstance(model, nn.Layer):
        seen.add(id(model))
        check(model)
    return _describe(model)


def _sequence_children(model):
    for i, op in enumerate(model.layers):
        attr = f"l{i}"
        if getattr(model, attr, None) is not op:
            raise ValueError(f"Sequence entry {i} differs from registered attribute {attr}")
        yield attr, op


def _child_slots(model):
    if isinstance(model, (nn.CNNWithPooling, nn.MLP)):
        return dict(_sequence_children(model))
    children = {name: getattr(model, name) for name in sorted(model._params)
                if getattr(model, name) is not None}
    if isinstance(model, nn.ResidualBlock):
        children["relu"] = model.relu
    return children


def _named_config(model, params):
    # The constructor parameters alone miss fine-tuning changes such as a
    # replaced head, a disabled bias or a new convolution stride.
    return {**_config(type(model).__name__, **params),
            "children": {name: _describe(op) for name, op in _child_slots(model).items()}}


def _describe(model):
    from .torch_graph import TorchGraph

    kind = type(model)
    name = kind.__name__
    if kind is TorchGraph:
        return model.config()
    if kind is nn.Sequential:
        config = {"layers": [_describe(op) for _, op in _sequence_children(model)]}
        if hasattr(model, "pytorch_names"):
            config["pytorch_names"] = list(model.pytorch_names)
        return config
    for function_name, function in _FUNCTIONS.items():
        if model is function:
            return _config(function_name)
    if kind in _FIELDS:
        params = {field: getattr(model, field) for field in _FIELDS[kind]}
        if kind in (nn.Linear, nn.Conv2d, nn.Deconv2d):
            params.update(nobias=model.b is None, dtype=np.dtype(model.dtype).name)
        elif isinstance(model, (nn.BatchNorm, nn.BatchNorm2d)):
            params["dtype"] = model.gamma.data.dtype.name
        return _config(name, **params)
    if kind in (nn.FusedConvReLU, nn.FusedConvBNReLU):
        params = _describe(model.conv)["params"]
        if kind is nn.FusedConvBNReLU:
            params.update(eps=model.bn.eps, momentum=model.bn.momentum)
        return _named_config(model, params)
    if kind in (nn.LeNet, nn.AlexNet, nn.ResNet18, nn.VGG):
        last = {nn.VGG: "fc2", nn.ResNet18: "fc"}.get(kind, "fc3")
        params = dict(in_channels=model.in_channels,
                      num_classes=getattr(getattr(model, last), "out_size", model.num_classes))
        if kind is nn.VGG:
            execution = [
                ("pool", None) if value == "M" else ("conv_bn_relu", (f"conv_{i}", f"bn_{i}"))
                for i, value in enumerate(nn.VGG.CONFIGS[model.cfg_name])
            ]
            if model._conv_layers != execution:
                raise ValueError("Unsupported custom VGG execution order")
            params["cfg"] = model.cfg_name
        return _named_config(model, params)
    if kind is nn.CNNWithPooling:
        return _named_config(model, dict(in_channels=model.layers[0].in_channels,
                                         num_classes=model.layers[-2].out_size))
    if kind is nn.ResidualBlock:
        return _named_config(model, dict(in_channels=(model.conv3.in_channels if model.conv3
                                                       else model.conv1.out_channels),
                                         out_channels=model.conv1.out_channels,
                                         stride=model.conv1.stride, downsample=model.downsample))
    if kind is nn.MLP:
        return _named_config(model, dict(fc_output_sizes=[layer.out_size for layer in model.layers],
                                         activation=_describe(model.activation)))
    raise ValueError(f"Unsupported model architecture: {name}")


def build_model(config, *, defer_weights=False):
    """Build a fresh model/operation from its config, including nested sequences."""
    if not isinstance(config, dict):
        raise ValueError("Model config must be an object")
    if "layers" in config and config.get("type", "Sequential") == "Sequential":
        if not isinstance(config["layers"], list):
            raise ValueError("Sequential layers must be a list")
        model = nn.Sequential(*(build_model(layer, defer_weights=defer_weights)
                                for layer in config["layers"]))
        if "pytorch_names" in config:
            names = config["pytorch_names"]
            if (not isinstance(names, list) or len(names) != len(model.layers) or
                    any(not isinstance(n, str) or not n or "." in n for n in names) or
                    len(set(names)) != len(names)):
                raise ValueError("Invalid PyTorch Sequential child names")
            model.pytorch_names = tuple(names)
        return model
    kind = config.get("type")
    if kind == "TorchGraph":
        from .torch_graph import TorchGraph
        return TorchGraph.from_config(config, defer_weights=defer_weights)
    params = dict(config.get("params", {}))
    if kind in _FUNCTIONS:
        if params:
            raise ValueError(f"{kind} does not accept constructor parameters")
        return _FUNCTIONS[kind]
    if kind not in _CLASSES:
        raise ValueError(f"Unsupported model architecture: {kind!r}")
    for field in ("kernel_size", "stride", "pad", "dilation"):
        if isinstance(params.get(field), list):
            params[field] = tuple(params[field])
    if kind == "MLP" and "activation" in params:
        params["activation"] = build_model(params["activation"], defer_weights=defer_weights)
    if defer_weights and kind in ("Linear", "Conv2d", "Deconv2d") and not params.get("depthwise"):
        input_dim = "in_size" if kind == "Linear" else "in_channels"
        size = params.pop(input_dim, None)
        model = _CLASSES[kind](**params)
        setattr(model, input_dim, size)
    else:
        model = _CLASSES[kind](**params)
    children = config.get("children", {})
    slots = _child_slots(model) if children and isinstance(model, nn.Layer) else {}
    for name, spec in children.items():
        # Only replace slots belonging to this model's built-in architecture.
        if name not in slots or not (isinstance(slots[name], (nn.Layer, Function)) or
                                     name == "relu" or isinstance(model, nn.CNNWithPooling)):
            raise ValueError(f"Unknown architecture child {kind}.{name}")
        if json.dumps(_describe(slots[name]), sort_keys=True) == json.dumps(spec, sort_keys=True):
            continue
        replacement = build_model(spec, defer_weights=defer_weights)
        setattr(model, name, replacement)
        if isinstance(model, (nn.CNNWithPooling, nn.MLP)):
            model.layers[int(name[1:])] = replacement
    return model


def from_torch_structure(module):
    """Translate a PyTorch Sequential/leaf into EnNeuro and map its state keys.

    Modules are supplied by the caller. Importing native EnNeuro configs does
    not require PyTorch. Unsupported operations or sharing fail explicitly.
    """
    import torch.nn as torch_nn

    if not isinstance(module, torch_nn.Module):
        raise TypeError("Expected an instantiated PyTorch module")

    seen_modules = set()
    seen_parameters = set()
    key_map = {}

    def visit(layer, source, target):
        cls = type(layer)
        location = source.rstrip(".") or "<root>"
        if id(layer) in seen_modules:
            raise ValueError(f"Shared PyTorch module at {location}")
        seen_modules.add(id(layer))
        if cls is torch_nn.Sequential:
            result = nn.Sequential(*(
                visit(child, f"{source}{name}.", f"{target}l{i}/")
                for i, (name, child) in enumerate(layer._modules.items())
            ))
            result.pytorch_names = tuple(layer._modules)
            return result
        for parameter in layer.parameters(recurse=False):
            if id(parameter) in seen_parameters:
                raise ValueError(f"Shared PyTorch parameter at {location}")
            seen_parameters.add(id(parameter))
        try:
            converted, names = _convert_torch_leaf(layer, torch_nn)
        except ValueError as exc:
            raise ValueError(f"{location} ({cls.__name__}): {exc}") from exc
        for external, native in names.items():
            key_map[source + external] = target + native
            torch_value = getattr(layer, external)
            getattr(converted, native).requires_grad = torch_value.requires_grad
        return converted

    return visit(module, "", ""), key_map


def _convert_torch_leaf(layer, torch_nn):
    cls = type(layer)
    if cls in (torch_nn.Linear, torch_nn.Conv2d, torch_nn.ConvTranspose2d,
               torch_nn.BatchNorm2d):
        if layer.weight is None:
            raise ValueError("conversion requires affine parameters")
        dtype = str(layer.weight.dtype).removeprefix("torch.")
        if dtype == "bfloat16":
            dtype = "float32"
        if dtype not in ("float16", "float32", "float64"):
            raise ValueError(f"unsupported dtype {dtype}")
        if cls is torch_nn.BatchNorm2d:
            if not layer.track_running_stats or layer.momentum is None:
                raise ValueError("requires running statistics and fixed momentum")
            result = TorchBatchNorm2d(layer.num_features, 1 - layer.momentum, layer.eps, dtype)
            return result, dict(weight="gamma", bias="beta", running_mean="running_mean",
                                running_var="running_var", num_batches_tracked="num_batches_tracked")
        names = {"weight": "W"}
        if layer.bias is not None:
            names["bias"] = "b"
        kwargs = dict(nobias=layer.bias is None, dtype=dtype)
        # The caller loads the source weights next. Leave the large array lazy
        # to avoid allocating/randomizing a second copy during conversion.
        if cls is torch_nn.Linear:
            result = nn.Linear(layer.out_features, **kwargs)
            result.in_size = layer.in_features
        else:
            if layer.padding_mode != "zeros" or isinstance(layer.padding, str):
                raise ValueError("requires numeric, zero-filled convolution padding")
            kwargs.update(kernel_size=layer.kernel_size, stride=layer.stride,
                          pad=layer.padding, dilation=layer.dilation)
            if cls is torch_nn.ConvTranspose2d:
                if layer.groups != 1 or any(layer.output_padding):
                    raise ValueError("requires groups=1 and output_padding=0")
                result = nn.Deconv2d(layer.out_channels, **kwargs)
            else:
                result = nn.Conv2d(layer.out_channels, groups=layer.groups, **kwargs)
            result.in_channels = layer.in_channels
        return result, names
    if cls is torch_nn.ReLU:
        return F.relu, {}
    if cls is torch_nn.Sigmoid:
        return F.sigmoid, {}
    if cls is torch_nn.Identity:
        return _identity, {}
    if cls is torch_nn.Flatten and (layer.start_dim, layer.end_dim) == (1, -1):
        return F.flatten, {}
    if cls is torch_nn.Softmax and layer.dim is not None:
        return F.Softmax(axis=layer.dim), {}
    if cls is torch_nn.MaxPool2d and not layer.ceil_mode and not layer.return_indices:
        if F.pair(layer.dilation) == (1, 1):
            return TorchMaxPool2d(layer.kernel_size, layer.stride, layer.padding), {}
    if cls is torch_nn.AvgPool2d and not layer.ceil_mode and layer.divisor_override is None:
        kh, kw = F.pair(layer.kernel_size)
        if kh == kw and (layer.count_include_pad or not any(F.pair(layer.padding))):
            return F.AveragePooling(layer.kernel_size, layer.stride, layer.padding), {}
    if cls is torch_nn.AdaptiveAvgPool2d and F.pair(layer.output_size) == (1, 1):
        return F.global_average_pooling, {}
    raise ValueError("unsupported PyTorch layer or constructor options")
