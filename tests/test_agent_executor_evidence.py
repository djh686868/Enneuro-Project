import numpy as np
import pytest

from eneuro.agent.car_executor import CarBehavioralCloningExecutor, TinySteeringRegressor
from eneuro.base import Config, Tensor
from eneuro.nn.optim import SGD
from eneuro.utils.serializer import Serializer


@pytest.mark.parametrize("stop_after", [1, None])
def test_vehicle_checkpoint_captures_last_validated_epoch(tmp_path, stop_after):
    cv2 = pytest.importorskip("cv2")
    (tmp_path / "IMG").mkdir()
    rows = ["center,steering"]
    for index in range(8):
        image = f"IMG/{index}.jpg"
        assert cv2.imwrite(str(tmp_path / image), np.full((8, 8, 3), index * 20, np.uint8))
        rows.append(f"{image},{index / 20}")
    (tmp_path / "driving_log.csv").write_text("\n".join(rows), encoding="utf-8")
    executor = CarBehavioralCloningExecutor(tmp_path, epochs=2, device="cpu", image_size=(8, 8))
    checkpoint = tmp_path / "trial.bin"
    observations = []
    config = {"lr": 0.001, "batch_size": 4, "optimizer": "sgd"}
    evidence = {"on_epoch": lambda *observation: observations.append(observation), "checkpoint": checkpoint}

    if stop_after is None:
        result = executor.execute(config, **evidence)
    else:
        result = executor.execute_with_progress(config, lambda epoch, objective: epoch == stop_after, **evidence)

    expected_epochs = stop_after or executor.epochs
    assert result.status == ("pruned" if stop_after else "completed")
    assert result.metrics["checkpoint"] == str(checkpoint)
    assert [epoch for epoch, _, _ in observations] == list(range(1, expected_epochs + 1))
    assert all(np.isfinite([loss, validation]).all() for _, loss, validation in observations)

    model = TinySteeringRegressor()
    with Config.no_grad(), Config.test_mode():
        model(Tensor(np.zeros((1, 3, 8, 8), dtype=np.float32)))
    params = {}
    model._flatten_params(params)
    optimizer = SGD([params[name] for name in sorted(params)], lr=0.001)
    assert Serializer.load_checkpoint_binary(checkpoint, model, optimizer) == expected_epochs
