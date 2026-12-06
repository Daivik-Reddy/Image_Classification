"""Quickly check that both models build, predict, save, and reload."""
import tempfile
from pathlib import Path

import numpy as np
from tensorflow import keras

from train import build_cnn, build_resnet50


def check_model(name, model):
    sample = np.zeros((1, 32, 32, 3), dtype=np.float32)
    predictions = model(sample, training=False).numpy()
    assert predictions.shape == (1, 10), f"{name} returned {predictions.shape}"

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / f"{name}.keras"
        model.save(model_path)
        reloaded = keras.models.load_model(model_path)
        reloaded_predictions = reloaded(sample, training=False).numpy()
        assert reloaded_predictions.shape == (1, 10), (
            f"Reloaded {name} returned {reloaded_predictions.shape}"
        )

    print(f"{name}: build, prediction, save, and reload passed")


if __name__ == "__main__":
    check_model("cnn", build_cnn())
    # Random ImageNet-backbone weights avoid a large download in this smoke check.
    check_model("resnet50", build_resnet50(weights=None))

