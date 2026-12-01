"""Measure CPU save/load time and file size with python code/tests/bench_serializer.py."""
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eneuro.nn.module import Linear, Sequential
from eneuro.utils.model_state import model_state_dict
from eneuro.utils.serializer import Serializer


def make_model():
    return Sequential(Linear(512, in_size=512), Linear(256, in_size=512),
                      Linear(10, in_size=256))


def main():
    np.random.seed(42)
    source = make_model()
    original = model_state_dict(source)
    print(f"CPU, float32, {sum(a.size for a in original.values()):,} parameters")
    print("Median over 5 saves and 5 loads into an existing model after one warm-up")
    with tempfile.TemporaryDirectory() as directory:
        for extension in ('json', 'npz'):
            path = Path(directory) / f'model.{extension}'
            target = make_model()
            save_ms, load_ms = [], []
            for iteration in range(6):
                start = perf_counter()
                Serializer.save(source, path)
                saved = perf_counter()
                Serializer.load(target, path)
                loaded = perf_counter()
                if iteration:
                    save_ms.append((saved - start) * 1000)
                    load_ms.append((loaded - saved) * 1000)
            for key, restored in model_state_dict(target).items():
                np.testing.assert_array_equal(restored, original[key])
            print(f"{extension:4} {path.stat().st_size:12,} bytes"
                  f"  save {statistics.median(save_ms):8.2f} ms"
                  f"  load {statistics.median(load_ms):8.2f} ms")


if __name__ == '__main__':
    main()
