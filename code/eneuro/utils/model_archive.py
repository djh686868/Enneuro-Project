"""Versioned, uncompressed NumPy model packages with an embedded JSON manifest."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import mkstemp

import numpy as np


@contextmanager
def atomic_path(path):
    """Publish only complete files, including when multiple writers share a path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix)
    os.close(fd)
    try:
        yield Path(temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def save_archive(model, path, config=None, model_id=None):
    from .architecture import describe_model
    from .model_state import model_state_dict, state_entries

    if config is None:
        try:
            config = describe_model(model)
        except ValueError:
            # A custom forward can still be restored into a supplied target.
            config = None
    values = model_state_dict(model, allow_uninitialized=True)
    entries = state_entries(model)
    manifest = {
        "format": "eneuro.model.v1",
        "model_type": type(model).__name__,
        "model_config": config,
        "model_id": model_id,
        "uninitialized": [key for key, value in values.items() if value is None],
        "frozen": [key for key, entry in entries.items() if not entry.parameter.requires_grad],
    }
    arrays = {f"tensors/{key}": value for key, value in values.items() if value is not None}
    for key, array in arrays.items():
        if array.dtype.kind not in "biufc":
            raise ValueError(f"Non-numeric parameter {key!r} has dtype {array.dtype}")
    arrays["__manifest__"] = np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
    with atomic_path(path) as temp, temp.open("wb") as handle:
        np.savez(handle, **arrays)


def read_archive(path):
    """Materialize each array exactly once and close the ZIP before returning."""
    with np.load(path, allow_pickle=False) as archive:
        if "__manifest__" not in archive.files:
            raise ValueError("Expected an EnNeuro model package with a __manifest__ entry")
        header = archive["__manifest__"]
        if header.dtype != np.uint8 or header.ndim != 1:
            raise ValueError("Invalid model manifest encoding")
        manifest = json.loads(header.tobytes().decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("format") != "eneuro.model.v1":
            raise ValueError("Unsupported EnNeuro model package version")
        for field in ("uninitialized", "frozen"):
            paths = manifest.get(field)
            if (not isinstance(paths, list) or any(not isinstance(k, str) for k in paths)
                    or len(set(paths)) != len(paths)):
                raise ValueError(f"Invalid {field} parameter paths in model manifest")
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate entries in model package")
        values = {}
        for key in archive.files:
            if key == "__manifest__":
                continue
            if not key.startswith("tensors/"):
                raise ValueError(f"Unknown model package entry {key!r}")
            values[key[len("tensors/"):]] = archive[key]
        for key in manifest["uninitialized"]:
            if key in values:
                raise ValueError(f"Duplicate parameter {key!r} in manifest")
            values[key] = None
        if set(manifest["frozen"]) - values.keys():
            raise ValueError("Unknown frozen parameter in manifest")
        return manifest, values
