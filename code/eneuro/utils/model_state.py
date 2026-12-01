"""Array-based parameter and persistent BatchNorm state for Layer trees."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..base.functions import pair
from ..base.parameter import Parameter
from ..nn.module import BatchNorm, Conv2d, Deconv2d, Layer, Linear

try:
    import cupy as cp
except ImportError:
    cp = None


@dataclass(frozen=True)
class StateEntry:
    layer: Layer
    name: str
    parameter: Parameter


@dataclass(frozen=True)
class LoadReport:
    loaded_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    mismatched_keys: tuple[str, ...]
    ignored_keys: tuple[str, ...] = ()


def state_entries(model: Layer) -> dict[str, StateEntry]:
    """List registered parameters, including frozen running statistics."""
    if not isinstance(model, Layer):
        raise TypeError("model must be an EnNeuro Layer")
    entries = {}
    ancestors = set()

    def visit(layer, prefix):
        if id(layer) in ancestors:
            raise ValueError(f"Cycle in model layers at {prefix!r}")
        ancestors.add(id(layer))
        for name in sorted(layer._params):
            if not name or '/' in name:
                raise ValueError(f"Invalid parameter path component {name!r}")
            key = prefix + name
            child = getattr(layer, name, None)
            if isinstance(child, Layer):
                visit(child, key + '/')
            elif isinstance(child, Parameter):
                entries[key] = StateEntry(layer, name, child)
        ancestors.remove(id(layer))

    visit(model, '')
    return entries


def model_state_dict(model: Layer, *, allow_uninitialized=False) -> dict:
    """Return named CPU arrays. NumPy-backed entries share storage with the model."""
    state = {}
    for key, entry in state_entries(model).items():
        data = entry.parameter.data
        if data is None and not allow_uninitialized:
            raise ValueError(f"Uninitialized parameter {key!r}. Run a forward pass before exporting weights.")
        if cp is not None and isinstance(data, cp.ndarray):
            data = cp.asnumpy(data)
        if data is not None:
            data = np.asarray(data)
            if data.dtype.kind not in 'biufc':
                raise ValueError(f"Unsupported array dtype {data.dtype} for parameter {key!r}")
        state[key] = data
    return state


def _expected_shape(entry):
    """A lazy input dimension may be unknown while the output dimension is fixed."""
    layer = entry.layer
    if entry.parameter.data is not None:
        return entry.parameter.data.shape
    if entry.name == 'W':
        if isinstance(layer, Linear):
            return (layer.in_size, layer.out_size)
        if isinstance(layer, Conv2d):
            channels = None if layer.in_channels is None else layer.in_channels // layer.groups
            return (layer.out_channels, channels, *pair(layer.kernel_size))
        if isinstance(layer, Deconv2d):
            return (layer.in_channels, layer.out_channels, *pair(layer.kernel_size))
    return None


def _prepare(entry, value, preserve_dtype, owned_arrays):
    expected = _expected_shape(entry)
    param = entry.parameter
    if value is None:
        if param.data is not None:
            raise ValueError(f"expected {expected}, received an uninitialized parameter")
        return None
    if cp is None or not isinstance(value, cp.ndarray):
        value = np.asarray(value)
    if value.dtype.kind not in 'biufc':
        raise ValueError(f"unsupported array dtype {value.dtype}")
    if expected is not None:
        if len(value.shape) != len(expected) or any(
            actual != size if size is not None else actual <= 0
            for actual, size in zip(value.shape, expected)
        ):
            raise ValueError(f"expected shape {expected}, received {value.shape}")
    dtype = value.dtype
    if not preserve_dtype:
        dtype = param.data.dtype if param.data is not None else getattr(entry.layer, 'dtype', value.dtype)
    if not np.can_cast(value.dtype, dtype, casting='same_kind'):
        raise ValueError(f"cannot load {value.dtype} into {dtype}")
    # Make independent writable storage before changing any parameters. A caller
    # may retain or memory-map the source arrays, or load from the same model.
    if param.device in ('cuda', 'gpu', 'cupy'):
        if cp is None:
            raise RuntimeError("Loading onto a GPU requires CuPy")
        if isinstance(param.data, cp.ndarray):
            with param.data.device:
                return cp.array(value, dtype=dtype, order='C', copy=True)
        return cp.array(value, dtype=dtype, order='C', copy=True)
    if cp is not None and isinstance(value, cp.ndarray):
        value = cp.asnumpy(value)
    # NPZ entries have private storage after their file is closed. The target
    # can take ownership without building a second full copy of the model.
    if owned_arrays and value.dtype == dtype and value.flags.c_contiguous and value.flags.writeable:
        return value
    return np.array(value, dtype=dtype, order='C', copy=True)


def _install(entry, value):
    layer, param = entry.layer, entry.parameter
    param.data = value
    param.grad = None
    if value is None:
        return
    if entry.name == 'W':
        if isinstance(layer, Linear):
            layer.in_size = value.shape[0]
        elif isinstance(layer, Conv2d):
            layer.in_channels = value.shape[1] * layer.groups
        elif isinstance(layer, Deconv2d):
            layer.in_channels = value.shape[0]
    if isinstance(layer, BatchNorm):
        if entry.name == 'running_mean':
            layer.moving_mean = value
        elif entry.name == 'running_var':
            layer.moving_var = value


def load_model_state_dict(model: Layer, state: Mapping, *, strict=True, ignored_keys=(),
                          unexpected_keys=(), preserve_dtype=False, _owned_arrays=False) -> LoadReport:
    """Load compatible arrays into existing Parameter objects on their target device.

    Strict loading validates the complete state before modification. Partial loading
    leaves incompatible entries untouched and reports their native parameter paths.
    External format adapters may supply unused source keys for the same report.
    Model reconstruction can preserve checkpoint dtypes by setting preserve_dtype.
    """
    if not isinstance(state, Mapping) or any(not isinstance(k, str) for k in state):
        raise TypeError("state must be a mapping of string parameter paths to arrays")
    entries = state_entries(model)
    missing = tuple(sorted(entries.keys() - state.keys()))
    unexpected = tuple(sorted((state.keys() - entries.keys()) | set(unexpected_keys)))
    prepared = {}
    errors = {}
    shared = {}
    for key, entry in entries.items():
        if key not in state:
            continue
        try:
            array = _prepare(entry, state[key], preserve_dtype, _owned_arrays)
        except (TypeError, ValueError) as exc:
            errors[key] = str(exc)
            continue
        identity = id(entry.parameter)
        if identity in shared:
            original = shared[identity]
            first = prepared[original]
            if first is not array:
                xp = cp if cp is not None and isinstance(first, cp.ndarray) else np
                if first is None or array is None or not xp.array_equal(first, array, equal_nan=True):
                    raise ValueError(f"Conflicting values for shared parameter paths {original!r} and {key!r}")
            array = first
        else:
            shared[identity] = key
        prepared[key] = array
    if strict and (missing or unexpected or errors):
        raise ValueError(f"Model state mismatch: missing={missing}, unexpected={unexpected}, mismatched={errors}")
    for key, array in prepared.items():
        _install(entries[key], array)
    return LoadReport(tuple(prepared), missing, unexpected, tuple(errors), tuple(sorted(ignored_keys)))
