"""Adapters between named external tensors and EnNeuro's native state loader."""
from collections.abc import Mapping
import inspect
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np

from ..nn.module import BatchNorm, BatchNorm2d, Conv2d, Deconv2d, Linear, Sequential
from .model_archive import atomic_path
from .model_state import load_model_state_dict, model_state_dict, state_entries


_TORCH_FILES = {".pt", ".pth", ".bin"}
WEIGHT_EXTENSIONS = _TORCH_FILES | {".safetensors"}
_NORM_LAYERS = (BatchNorm, BatchNorm2d)


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch checkpoint I/O requires the optional torch package") from exc
    return torch


def _safetensors():
    try:
        from safetensors import numpy as safe_numpy
    except ImportError as exc:
        raise ImportError("Install safetensors to read or write .safetensors files") from exc
    return safe_numpy


def _read_file(path):
    ext = path.suffix.lower()
    if ext == ".safetensors":
        try:
            return _safetensors().load_file(str(path))
        except TypeError as exc:
            if "bfloat16" not in str(exc):
                raise
            # Older NumPy installations have no registered bfloat16 dtype.
            # Use the torch backend to widen just these tensors on conversion.
            try:
                from safetensors.torch import load_file
            except ImportError:
                raise ImportError("Loading bfloat16 safetensors requires torch or NumPy bfloat16 support") from exc
            return load_file(str(path), device="cpu")
    if ext in _TORCH_FILES:
        # Older torch.load versions dispatch TorchScript and TAR containers
        # through separate readers even when weights_only=True is requested.
        # Accept torch.save's tensor ZIP or the legacy pickle stream.
        with path.open("rb") as handle:
            zipped = handle.read(4) == b"PK\x03\x04"
            handle.seek(0)
            if zipped:
                with ZipFile(handle) as archive:
                    if any(name.endswith("/constants.pkl") for name in archive.namelist()):
                        raise ValueError("Expected a tensor state_dict, received a TorchScript archive")
            else:
                try:
                    archive = tarfile.open(fileobj=handle, mode="r:")
                except tarfile.ReadError:
                    pass
                else:
                    archive.close()
                    raise ValueError("TAR model archives are unsupported; export a tensor state_dict")
        torch = _torch()
        options = {"map_location": "cpu", "weights_only": True}
        # mmap was added in PyTorch 2.1. Always retain weights_only.
        if zipped and "mmap" in inspect.signature(torch.load).parameters:
            options["mmap"] = True
        return torch.load(path, **options)
    raise ValueError(f"Unsupported pretrained weights extension {ext!r}")


def _source_state(source):
    state = source if isinstance(source, Mapping) else _read_file(Path(source))
    if not isinstance(state, Mapping):
        raise TypeError("Expected a state_dict mapping of names to tensors")
    for wrapper in ("state_dict", "model_state_dict", "model"):
        if isinstance(state.get(wrapper), Mapping):
            state = state[wrapper]
            break
    if any(not isinstance(key, str) for key in state):
        raise TypeError("State dict keys must be strings")
    return state


def _external_name(model, key, entry, layout):
    parents = key.split("/")[:-1]
    parent = model
    path = []
    for attr in parents:
        if isinstance(parent, Sequential) and attr.startswith("l") and attr[1:].isdigit():
            names = getattr(parent, "pytorch_names", None) if layout == "pytorch" else None
            path.append(attr[1:] if names is None else names[int(attr[1:])])
        else:
            path.append(attr)
        parent = getattr(parent, attr)
    name = entry.name
    if isinstance(entry.layer, (Linear, Conv2d, Deconv2d)):
        kernel = "weight" if layout == "pytorch" else "kernel"
        name = {"W": kernel, "b": "bias"}.get(name, name)
    elif isinstance(entry.layer, _NORM_LAYERS):
        if layout == "pytorch":
            name = {"gamma": "weight", "beta": "bias"}.get(name, name)
        else:
            name = {"running_mean": "moving_mean", "running_var": "moving_variance"}.get(name, name)
    sep = "." if layout == "pytorch" else "/"
    return sep.join([*path, name])


def _numpy(value):
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
        # NumPy has no built-in bfloat16. Every bfloat16 value is exact in float32.
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        return value.numpy()
    if hasattr(value, "get") and type(value).__module__.startswith("cupy"):
        return value.get()
    array = np.asarray(value)
    if array.dtype.name == "bfloat16":
        return array.astype(np.float32)
    return array


def _to_native(entry, value, layout):
    array = _numpy(value)
    if entry.name != "W":
        return array
    if layout == "pytorch" and isinstance(entry.layer, Linear) and array.ndim == 2:
        return array.T
    if layout == "keras" and isinstance(entry.layer, (Conv2d, Deconv2d)) and array.ndim == 4:
        if isinstance(entry.layer, Conv2d) and entry.layer.depthwise:
            kh, kw, channels, multiplier = array.shape
            return array.transpose(2, 3, 0, 1).reshape(channels * multiplier, 1, kh, kw)
        return array.transpose(3, 2, 0, 1)
    return array


def load_weights(model, source, *, strict=True, key_map=None, layout="pytorch"):
    """Load tensors into an existing model. Return the native loader's LoadReport.

    PyTorch and Keras layouts describe both tensor names and axis order.
    Map an exact source name to a native slash path with key_map, or map it to
    None to ignore it. strict=False skips incompatible tensors for fine-tuning.
    Keras accepts named arrays or safetensors, including optional ':0' suffixes.
    """
    if layout not in {"pytorch", "keras", "native"}:
        raise ValueError(f"Unknown tensor layout {layout!r}")
    state = _source_state(source)
    entries = state_entries(model)
    key_map = {} if key_map is None else key_map
    names = {}
    ignored_names = set()
    for key, entry in entries.items():
        name = key if layout == "native" else _external_name(model, key, entry, layout)
        if name in names:
            raise ValueError(f"Ambiguous external name {name!r}")
        names[name] = key
        if layout == "pytorch" and isinstance(entry.layer, _NORM_LAYERS) and entry.name == "running_mean":
            ignored_names.add(name.removesuffix("running_mean") + "num_batches_tracked")
        if (layout == "keras" and isinstance(entry.layer, Conv2d)
                and entry.layer.depthwise and entry.name == "W"):
            names[name.removesuffix("kernel") + "depthwise_kernel"] = key

    # Named torch.Sequential containers can rename the BatchNorm path as well.
    if layout == "pytorch":
        for src, dest in key_map.items():
            if (dest in entries and isinstance(entries[dest].layer, _NORM_LAYERS)
                    and entries[dest].name == "running_mean" and src.endswith("running_mean")):
                ignored_names.add(src.removesuffix("running_mean") + "num_batches_tracked")

    converted, unexpected, ignored = {}, [], []
    for original, value in state.items():
        name = original
        if layout == "keras":
            name = name.removesuffix(":0")
        if layout == "pytorch" and name not in names and name not in ignored_names:
            name = name.removeprefix("module.")
        if original in key_map:
            key = key_map[original]
            if key is None:
                ignored.append(original)
                continue
            if key not in entries:
                raise ValueError(f"Destination {key!r} for {original!r} does not exist in model")
        elif name in names:
            key = names[name]
        elif name in ignored_names:
            ignored.append(original)
            continue
        else:
            unexpected.append(original)
            continue
        if key in converted:
            raise ValueError(f"Multiple source keys map to {key!r} (including {original!r})")
        if layout == "native":
            converted[key] = value
        else:
            converted[key] = _to_native(entries[key], value, layout)

    return load_model_state_dict(model, converted, strict=strict, unexpected_keys=unexpected,
                                 ignored_keys=ignored)


def save_weights(model, path):
    """Export a PyTorch-layout state_dict, using zero for untracked BN counters."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in WEIGHT_EXTENSIONS:
        raise ValueError(f"Unsupported pretrained weights extension {ext!r}")
    entries = state_entries(model)
    arrays = {}
    for key, array in model_state_dict(model).items():
        entry = entries[key]
        name = _external_name(model, key, entry, "pytorch")
        if name in arrays:
            raise ValueError(f"Ambiguous external name {name!r}")
        if entry.name == "W" and isinstance(entry.layer, Linear):
            array = array.T
        arrays[name] = np.require(array, requirements=["C"])
        if (isinstance(entry.layer, _NORM_LAYERS) and entry.name == "running_mean"
                and not hasattr(entry.layer, "num_batches_tracked")):
            arrays[name.removesuffix("running_mean") + "num_batches_tracked"] = np.array(0, dtype=np.int64)
    with atomic_path(path) as temporary:
        if ext == ".safetensors":
            _safetensors().save_file(arrays, str(temporary), metadata={"format": "pt"})
        else:
            torch = _torch()
            torch.save({key: torch.from_numpy(arr) for key, arr in arrays.items()}, temporary)
