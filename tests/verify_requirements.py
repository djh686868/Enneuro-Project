"""Smoke-test the default installation with synthetic data and no running server."""

import sys
from importlib import import_module
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

    import matplotlib

    matplotlib.use("Agg")

    import numpy as np
    import pandas as pd

    from eneuro.base import Tensor
    from eneuro.utils import Visualizer
    from web_server.main import app
    from web_server.schemas import BuildModelRequest

    for module in ("eneuro.distributed.autodrive", "eneuro.explainability", "serving.client", "serving.server"):
        import_module(module)

    inputs = Tensor(pd.DataFrame({"input": [1, 2]}, dtype=np.float32).to_numpy())
    np.testing.assert_array_equal((inputs * 2).data, [[2], [4]])
    Visualizer(num_classes=2)

    request = BuildModelRequest(preset="lenet")
    assert request.model_dump(exclude_none=True) == {"preset": "lenet"}
    upload = app.openapi()["paths"]["/api/datasets/upload"]["post"]
    assert "multipart/form-data" in upload["requestBody"]["content"]

    print("Default requirements smoke test passed.")


if __name__ == "__main__":
    main()
