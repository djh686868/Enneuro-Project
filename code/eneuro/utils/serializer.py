from pathlib import Path
from ..utils import StateDict
from ..nn.module import Layer, Module, Sequential
from ..nn.optim import Optimizer
from ..ao import GraphExecutor
from ..base import Tensor
from ..base.functions import get_array_module
import json
import inspect
import os
import pickle

import numpy as np
from .architecture import build_model, from_torch_structure
from .model_archive import read_archive, save_archive
from .model_state import load_model_state_dict, state_entries
from . import pretrained

try:
    import cupy as cp
except Exception:  # pragma: no cover
    cp = None


def _config_path(weights_path: Path) -> Path:
    """foo.json → foo.config.json"""
    return weights_path.with_name(weights_path.stem + '.config.json')


def _legacy_weights(payload):
    params = payload.get("model_state", payload).get("params")
    if not isinstance(params, dict):
        raise ValueError("Expected EnNeuro JSON model parameters")
    return {key: entry["data"] for key, entry in params.items()}


def _model_file_type(path):
    suffix = path.suffix.lower()
    if suffix in pretrained.WEIGHT_EXTENSIONS | {".npz"}:
        # Older Serializer.save wrote JSON irrespective of the filename.
        with path.open("rb") as handle:
            prefix = handle.read(16).lstrip()
            if prefix.startswith(b"{") and prefix[1:].lstrip().startswith(b'"'):
                return ".json"
    return suffix


def _auto_model_config(model: Module) -> dict | None:
    """
    尝试从模型构造函数签名和实例属性中自动推导 model_config。
    规则：遍历 __init__ 的非 self 参数，若模型实例有同名属性则取其值。
    推导失败时返回 None（不报错）。
    """
    try:
        sig = inspect.signature(type(model).__init__)
        params = {}
        for name, param in sig.parameters.items():
            if name == 'self':
                continue
            if hasattr(model, name):
                params[name] = getattr(model, name)
            elif param.default is not inspect.Parameter.empty:
                params[name] = param.default
            else:
                return None   # 有必填参数但找不到对应属性，放弃推导
        config = {"type": type(model).__name__, "params": params}
        # Some constructors (for example ``Sequential(*layers)``) expose
        # live Layer/function objects as attributes.  They are useful for
        # model execution but cannot be represented in JSON.  Treat the
        # automatic config as best effort and skip it when it is not JSON
        # serializable; explicit ``model_config`` remains fully supported.
        json.dumps(config, ensure_ascii=False)
        return config
    except Exception:
        return None


class Serializer:
    """Model packages (.npz), external weights, and legacy Web JSON/checkpoints."""

    @staticmethod
    def from_pytorch(source):
        """Convert an instantiated PyTorch CNN into a trainable EnNeuro model.

        Sequential and leaf modules are translated directly. For custom modules
        the supported static, single-input operations in their FX trace are used.
        """
        import torch.nn as torch_nn
        if not isinstance(source, torch_nn.Module):
            raise TypeError("Expected an instantiated torch.nn.Module")
        if type(source).__module__.startswith("torch.nn.modules."):
            model, key_map = from_torch_structure(source)
        else:
            from .torch_graph import from_torch_graph
            model, key_map = from_torch_graph(source)
        if not isinstance(model, Layer):
            model = Sequential(model)
        pretrained.load_weights(model, source.state_dict(), key_map=key_map)
        return model

    @staticmethod
    def from_keras(source):
        """Import a built Keras Sequential dense network and its trained weights."""
        from .keras_import import from_keras
        return from_keras(source)

    @staticmethod
    def load_weights(model, source, *, strict=True, key_map=None, layout=None):
        """Load matching weights into an existing target. Return a LoadReport.

        Paths select the file format. A plain mapping defaults to PyTorch names
        and layout. Pass layout='keras' or 'native' for those conventions.
        key_map maps source names to target slash paths (or None to ignore).
        """
        if isinstance(source, (str, os.PathLike)):
            path = Path(source)
            suffix = _model_file_type(path)
            if suffix == ".npz":
                _, source = read_archive(path)
                layout = layout or "native"
                if layout == "native" and key_map is None:
                    return load_model_state_dict(model, source, strict=strict, _owned_arrays=True)
            elif suffix == ".json":
                with path.open(encoding="utf-8") as handle:
                    data = json.load(handle)
                source = _legacy_weights(data)
                layout = layout or "native"
        return pretrained.load_weights(model, source, strict=strict, key_map=key_map,
                                       layout=layout or "pytorch")

    @staticmethod
    def load_model(path, *, model_config=None, model_factory=None, device="cpu",
                   layout=None, key_map=None):
        """Reconstruct a model and load all weights. A factory takes no arguments.

        Native packages embed supported architectures. For a weights-only file
        or custom forward, supply a config (dict or JSON path) or a local factory.
        layout and key_map apply to external weight files.
        """
        path = Path(path)
        suffix = _model_file_type(path)
        manifest = {}
        source = path
        if suffix in {".npz", ".json"} and (layout is not None or key_map is not None):
            raise ValueError("Use load_weights to remap an EnNeuro package into an existing model")
        if suffix == ".npz":
            manifest, source = read_archive(path)
        elif suffix == ".json":
            with path.open(encoding="utf-8") as handle:
                manifest = json.load(handle)
            source = _legacy_weights(manifest)
            if model_config is None and model_factory is None and not manifest.get("model_config"):
                sidecar = _config_path(path)
                if sidecar.is_file():
                    with sidecar.open(encoding="utf-8") as handle:
                        model_config = json.load(handle).get("model_config")
        if model_factory is not None:
            model = model_factory()
        else:
            config = model_config if model_config is not None else manifest.get("model_config")
            if config is None:
                raise ValueError("No reconstructible architecture. Supply model_config or model_factory.")
            if isinstance(config, (str, os.PathLike)):
                with open(config, encoding="utf-8") as handle:
                    config = json.load(handle)
                config = config.get("model_config", config)
            model = build_model(config, defer_weights=True)
        if not isinstance(model, Layer):
            raise TypeError("Expected an EnNeuro Layer as the model root")
        model.to(device)
        if suffix == ".npz":
            load_model_state_dict(model, source, preserve_dtype=True, _owned_arrays=True)
            frozen = set(manifest["frozen"])
            for key, entry in state_entries(model).items():
                entry.parameter.requires_grad = key not in frozen
        elif suffix == ".json":
            load_model_state_dict(model, source)
            saved = manifest.get("model_state", manifest)["params"]
            for key, entry in state_entries(model).items():
                if "requires_grad" in saved[key]:
                    entry.parameter.requires_grad = saved[key]["requires_grad"]
        else:
            Serializer.load_weights(model, source, layout=layout, key_map=key_map)
        return model

    @staticmethod
    def save(state: StateDict,
             path: str | Path,
             model_config: dict = None,
             model_id: str = None) -> None:
        """Save .npz model packages, external weight files, or legacy JSON state."""
        path = Path(path)

        if isinstance(state, Layer):
            if path.suffix.lower() == ".npz":
                return save_archive(state, path, model_config, model_id)
            if path.suffix.lower() in pretrained.WEIGHT_EXTENSIONS:
                if model_config is not None or model_id is not None:
                    raise ValueError("Use .npz to include model configuration or model ID")
                return pretrained.save_weights(state, path)
        if isinstance(state, Module):
            data = {
                "model_type": type(state).__name__,
                "model_state": state.to_dict(),
            }
            if model_id is not None:
                data["model_id"] = model_id
            if model_config is not None:
                data["model_config"] = model_config
        elif isinstance(state, Optimizer):
            data = {"optim_state": state.to_dict()}
        elif isinstance(state, GraphExecutor):
            data = {"graph_executor_state": state.to_dict()}
        else:
            data = state.to_dict()
            print("Warning: Unstandard StateDict Saved!")

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # 只有模型需要架构配置；其它 StateDict 不应触发模型配置推导。
        if isinstance(state, Module):
            if model_config is None:
                model_config = _auto_model_config(state)
            if model_config is not None:
                cfg_data = {
                    "model_type": type(state).__name__,
                    "model_config": model_config,
                }
                if model_id is not None:
                    cfg_data["model_id"] = model_id
                with open(_config_path(path), 'w', encoding='utf-8') as f:
                    json.dump(cfg_data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(state: StateDict, path: str | Path) -> None:
        """Load a model's weights or restore legacy JSON state in place."""
        if isinstance(state, Layer):
            suffix = _model_file_type(Path(path))
            if suffix == ".npz":
                _, source = read_archive(path)
                load_model_state_dict(state, source, _owned_arrays=True)
                return
            if suffix in pretrained.WEIGHT_EXTENSIONS:
                pretrained.load_weights(state, path)
                return
        with open(path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        data = dict(loaded)

        if isinstance(state, Module):
            values = data.get('model_state', data)
        elif isinstance(state, Optimizer):
            values = data.get('optim_state', data.get('model_state', data))
        elif isinstance(state, GraphExecutor):
            values = data.get('graph_executor_state', data.get('model_state', data))
        else:
            values = data
            print("Warning: Unstandard StateDict Loaded!")

        state.from_dict(values)

    @staticmethod
    def save_checkpoint(model: Module,
                        optimizer: Optimizer,
                        epoch: int,
                        path: str,
                        model_config: dict = None,
                        model_id: str = None) -> None:
        """保存训练断点（模型 + 优化器 + epoch），同时写出独立 config 文件。"""
        path = Path(path)
        if path.suffix.lower() in {'.pkl', '.pickle', '.bin'}:
            return Serializer.save_checkpoint_binary(model, optimizer, epoch, path,
                                                     model_config=model_config,
                                                     model_id=model_id)
        data = {
            "model_type":  type(model).__name__,
            "model_state": model.to_dict(),
            "optim_state": optimizer.to_dict(),
            "epoch":       epoch,
        }
        if model_id is not None:
            data["model_id"] = model_id
        if model_config is not None:
            data["model_config"] = model_config

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        if model_config is None:
            model_config = _auto_model_config(model)

        if model_config is not None:
            cfg_data = {
                "model_type":   type(model).__name__,
                "model_config": model_config,
            }
            if model_id is not None:
                cfg_data["model_id"] = model_id
            with open(_config_path(path), 'w', encoding='utf-8') as f:
                json.dump(cfg_data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def save_checkpoint_binary(model: Module,
                               optimizer: Optimizer,
                               epoch: int,
                               path: str | Path,
                               model_config: dict = None,
                               model_id: str = None) -> None:
        """Save a compact binary checkpoint without converting arrays to JSON lists.

        The legacy JSON format is retained for interoperability, while the
        binary format is intended for GPU training checkpoints.  Arrays are
        copied to CPU NumPy storage before pickling, so the file is portable
        across CUDA devices and does not retain a CuPy memory pool reference.
        A temporary file plus ``os.replace`` prevents an interrupted save from
        corrupting the previous completed checkpoint.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        def cpu_array(value):
            if cp is not None and isinstance(value, cp.ndarray):
                return cp.asnumpy(value)
            if isinstance(value, np.ndarray):
                return np.asarray(value)
            return value

        def copy_tree(value):
            if isinstance(value, dict):
                return {key: copy_tree(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(copy_tree(item) for item in value)
            return cpu_array(value)

        params = {}
        flat = {}
        model._flatten_params(flat)
        for key, param in flat.items():
            params[key] = {
                'data': cpu_array(param.data),
                # Epoch checkpoints are written after optimizer.step(), so
                # gradients are transient and are recomputed before the next
                # batch.  Omitting them keeps GPU checkpoints compact and
                # avoids serializing stale activation-sized float64 buffers.
                'grad': None,
                'requires_grad': param.requires_grad,
                'name': param.name,
            }

        payload = {
            'format': 'eneuro.binary_checkpoint.v1',
            'model_type': type(model).__name__,
            'model_state': {
                'metadata': getattr(model, 'metadata', {}),
                'params': params,
                'training': getattr(model, 'training', True),
                'model_class': type(model).__name__,
            },
            'optim_state': copy_tree(getattr(optimizer, '_state', {})),
            'epoch': int(epoch),
        }
        if model_id is not None:
            payload['model_id'] = model_id
        if model_config is not None:
            payload['model_config'] = model_config

        tmp_path = path.with_name(path.name + '.tmp')
        with open(tmp_path, 'wb') as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)

        if model_config is None:
            model_config = _auto_model_config(model)
        if model_config is not None:
            cfg_data = {
                'model_type': type(model).__name__,
                'model_config': model_config,
            }
            if model_id is not None:
                cfg_data['model_id'] = model_id
            with open(_config_path(path), 'w', encoding='utf-8') as handle:
                json.dump(cfg_data, handle, ensure_ascii=False, indent=2)

    @staticmethod
    def load_checkpoint(path: str,
                        model: Module,
                        optimizer: Optimizer) -> int:
        """加载断点，返回已训练 epoch 数。"""
        path_obj = Path(path)
        if path_obj.suffix.lower() in {'.pkl', '.pickle', '.bin'}:
            return Serializer.load_checkpoint_binary(path_obj, model, optimizer)
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        model.from_dict(data.get('model_state', {}))
        optimizer.from_dict(data.get('optim_state', {}))
        return data.get('epoch', 0)

    @staticmethod
    def load_checkpoint_binary(path: str | Path,
                               model: Module,
                               optimizer: Optimizer) -> int:
        """Load a checkpoint produced by :meth:`save_checkpoint_binary`."""
        with open(path, 'rb') as handle:
            payload = pickle.load(handle)

        flat = {}
        model._flatten_params(flat)
        for key, saved in payload.get('model_state', {}).get('params', {}).items():
            if key not in flat:
                continue
            param = flat[key]
            if saved.get('data') is None:
                param.data = None
                param.grad = None
                param.requires_grad = saved.get('requires_grad', False)
                param.name = saved.get('name')
                continue
            if param.data is None:
                existing = next(
                    (item.data for item in flat.values() if item.data is not None),
                    None,
                )
                xp = get_array_module(existing) if existing is not None else np
                target_dtype = np.asarray(saved['data']).dtype
            else:
                xp = get_array_module(param.data)
                target_dtype = param.data.dtype
            param.data = xp.asarray(saved['data'], dtype=target_dtype)
            if saved.get('grad') is None:
                param.grad = None
            else:
                param.grad = Tensor(
                    xp.asarray(saved['grad'], dtype=param.data.dtype),
                    requires_grad=False,
                )
            param.requires_grad = saved.get('requires_grad', False)
            param.name = saved.get('name')

        state = payload.get('optim_state', {})
        # Restore optimizer arrays on the same backend as the model.  Keeping
        # them as CPU NumPy arrays would force every Adam step to copy each
        # momentum buffer back to the GPU after a resume.
        backend_sample = next(
            (item.data for item in flat.values() if item.data is not None),
            None,
        )
        xp = get_array_module(backend_sample) if backend_sample is not None else np

        def restore_tree(value):
            if isinstance(value, dict):
                return {key: restore_tree(item) for key, item in value.items()}
            if isinstance(value, np.ndarray):
                return xp.asarray(value)
            return value

        optimizer._state = restore_tree(state)
        if hasattr(model, 'training'):
            model.training = payload.get('model_state', {}).get(
                'training', getattr(model, 'training', True)
            )
        return int(payload.get('epoch', 0))
