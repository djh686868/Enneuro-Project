"""A small differentiable EnNeuro graph for supported PyTorch FX CNN operations."""
import copy
import operator

from ..base import functions as F
from ..base.core import Function
from ..nn.module import Module


class TorchGraph(Module):
    """Layer paths mirror the original hierarchy so external state dicts remain usable."""

    def __init__(self, layers, steps):
        super().__init__()
        self._layer_paths = tuple(layers)
        for path, layer in layers.items():
            parent = self
            parts = path.split(".")
            for index, part in enumerate(parts):
                if not (part.isidentifier() or part.isdecimal()) or part.startswith("_"):
                    raise ValueError(f"Unsupported module path {path!r}")
                if index == len(parts) - 1:
                    if hasattr(parent, part):
                        raise ValueError(f"Module path collision: {path}")
                    setattr(parent, part, layer)
                else:
                    if not hasattr(parent, part):
                        setattr(parent, part, Module())
                    parent = getattr(parent, part)
                    if type(parent) is not Module:
                        raise ValueError(f"Invalid parent module for {path!r}")
        self._steps = []
        for step in steps:
            op, *args = step
            if op == "layer":
                if len(args) != 2 or args[0] not in layers:
                    raise ValueError(f"Invalid layer step {step!r}")
                args = args[1:]
            elif op not in {"relu", "sigmoid", "flatten", "add"}:
                raise ValueError(f"Unsupported graph operation {op!r}")
            if len(args) != (2 if op == "add" else 1) or any(
                type(i) is not int or not 0 <= i <= len(self._steps) for i in args
            ):
                raise ValueError(f"Invalid inputs to graph step {step!r}")
            self._steps.append(tuple(step))

    def forward(self, x):
        values = [x.to(self.device)]
        for op, *args in self._steps:
            if op == "layer":
                layer = self.get_layer(args[0])
                # Function instances retain their own backward context.
                if isinstance(layer, Function):
                    layer = copy.copy(layer)
                value = layer(values[args[1]])
            elif op == "add":
                value = values[args[0]] + values[args[1]]
            else:
                value = getattr(F, op)(values[args[0]])
            values.append(value)
        return values[-1]

    def config(self):
        from .architecture import describe_model
        return {"type": "TorchGraph", "layers": {
            path: describe_model(self.get_layer(path)) for path in self._layer_paths
        }, "steps": self._steps}

    def get_layer(self, path):
        return operator.attrgetter(path)(self)

    @classmethod
    def from_config(cls, config, *, defer_weights=False):
        from .architecture import build_model
        return cls({key: build_model(spec, defer_weights=defer_weights)
                    for key, spec in config["layers"].items()},
                   config["steps"])


def _trace_for_training(source):
    """FX specializes Python branches on self.training when tracing."""
    from torch.fx import symbolic_trace
    from torch.fx.proxy import TraceError

    # Tracing custom forward() and toggling train/eval may modify attributes.
    # Work on one private copy and never toggle the caller's module hierarchy.
    model = copy.deepcopy(source)
    try:
        train_graph = symbolic_trace(model.train())
        eval_graph = symbolic_trace(model.eval())
    except TraceError as exc:
        raise ValueError(f"Cannot trace this PyTorch forward: {exc}") from exc
    if train_graph.code != eval_graph.code:
        raise ValueError("PyTorch forward traces different operations in train and eval modes")
    return train_graph


def _tensor_index(value, indexes):
    from torch.fx import Node

    if not isinstance(value, Node) or value not in indexes:
        raise ValueError(f"Expected a tensor from an earlier graph node, received {value!r}")
    return indexes[value]


def _flatten(input, start_dim=0, end_dim=-1):
    if (start_dim, end_dim) != (1, -1):
        raise ValueError("Only flatten(start_dim=1, end_dim=-1) is supported")
    return input


def _pool(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
          return_indices=False):
    from .architecture import TorchMaxPool2d

    def dimensions(value, minimum):
        if type(value) is int:
            value = (value, value)
        if not (isinstance(value, (tuple, list)) and len(value) == 2 and
                all(type(n) is int and n >= minimum for n in value)):
            raise ValueError(f"Expected constant pooling dimensions >= {minimum}, received {value!r}")
        return tuple(value)

    if dimensions(dilation, 1) != (1, 1) or ceil_mode or return_indices:
        raise ValueError("max_pool2d requires dilation=1, ceil_mode=False and return_indices=False")
    kernel = dimensions(kernel_size, 1)
    strides = kernel if stride is None else dimensions(stride, 1)
    pad = dimensions(padding, 0)
    if any(p > k // 2 for p, k in zip(pad, kernel)):
        raise ValueError("max_pool2d padding exceeds half the kernel size")
    return input, TorchMaxPool2d(kernel, strides, pad)


def _functional_step(node, indexes, layers, module_names):
    import torch

    args, kwargs = node.args, node.kwargs
    if node.target in (operator.add, torch.add) and len(args) == 2 and not kwargs:
        return ("add", _tensor_index(args[0], indexes), _tensor_index(args[1], indexes))
    if node.target in (torch.relu, torch.nn.functional.relu, torch.sigmoid):
        if len(args) == 1 and kwargs.keys() <= {"inplace"} and not kwargs.get("inplace"):
            op = "sigmoid" if node.target is torch.sigmoid else "relu"
            return (op, _tensor_index(args[0], indexes))
    if node.target is torch.flatten:
        return ("flatten", _tensor_index(_flatten(*args, **kwargs), indexes))
    if node.target is torch.nn.functional.max_pool2d:
        value, layer = _pool(*args, **kwargs)
        name = f"fx_{node.name}"
        while name in module_names or name in layers:
            name += "_"
        layers[name] = layer
        return ("layer", name, _tensor_index(value, indexes))
    raise ValueError(f"Unsupported PyTorch function or arguments at {node.format_node()}")


def _method_step(node, indexes, sizes):
    args = node.args
    if node.target == "flatten":
        return ("flatten", _tensor_index(_flatten(*args, **node.kwargs), indexes))
    if node.target == "size" and len(args) == 2 and args[1] == 0 and not node.kwargs:
        sizes[node] = _tensor_index(args[0], indexes)
        return None
    if node.target in ("view", "reshape") and len(args) == 3 and args[2] == -1 and not node.kwargs:
        index = _tensor_index(args[0], indexes)
        if sizes.get(args[1]) == index:
            return ("flatten", index)
    raise ValueError(f"Unsupported shape operation at {node.format_node()}")


def from_torch_graph(source):
    """Translate a single-input CNN forward, preserving source parameter paths."""
    from .architecture import from_torch_structure

    traced = _trace_for_training(source)
    layers, key_map, indexes, sizes = {}, {}, {}, {}
    steps = []
    parameters = set()
    module_names = set(traced._modules)
    for node in traced.graph.nodes:
        args = node.args
        if node.op == "placeholder" and not indexes and not args:
            indexes[node] = 0
            continue
        if node.op == "output":
            if len(args) == 1 and _tensor_index(args[0], indexes) == len(steps):
                return TorchGraph(layers, steps), key_map
            raise ValueError("Expected a single tensor output from the final PyTorch graph node")
        if node.op == "call_module" and len(args) == 1 and not node.kwargs:
            index = _tensor_index(args[0], indexes)
            path = node.target
            child = traced.get_submodule(path)
            if path not in layers:
                ids = {id(param) for param in child.parameters()}
                if ids & parameters:
                    raise ValueError(f"Shared PyTorch parameters at {path!r}")
                parameters.update(ids)
                layers[path], names = from_torch_structure(child)
                for key, native in names.items():
                    key_map[f"{path}.{key}"] = path.replace(".", "/") + "/" + native
            if getattr(child, "inplace", False) and len(args[0].users) > 1:
                raise ValueError(f"In-place operation on shared activation at {path!r}")
            step = ("layer", path, index)
        elif node.op == "call_function":
            step = _functional_step(node, indexes, layers, module_names)
        elif node.op == "call_method":
            step = _method_step(node, indexes, sizes)
            if step is None:
                continue
        else:
            raise ValueError(f"Unsupported PyTorch graph node: {node.format_node()}")
        steps.append(step)
        indexes[node] = len(steps)
    raise ValueError("Expected a single tensor output from the PyTorch model")
