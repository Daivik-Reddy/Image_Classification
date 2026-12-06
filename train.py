"""Train a CIFAR-10 CNN or an ImageNet-initialized ResNet50 classifier."""
import argparse
from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


def build_cnn():
    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="small_cifar_cnn")


def build_resnet50(weights="imagenet"):
    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Resizing(224, 224)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    # ResNet50's ImageNet weights expect BGR input with ImageNet means removed.
    # A frozen 1x1 convolution performs that transform and saves cleanly in .keras files.
    preprocess = layers.Conv2D(
        filters=3,
        kernel_size=1,
        use_bias=True,
        trainable=False,
        name="resnet50_preprocessing",
    )
    x = preprocess(x)
    kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)
    kernel[0, 0] = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    bias = np.array([-103.939, -116.779, -123.68], dtype=np.float32)
    preprocess.set_weights([kernel, bias])
    backbone = keras.applications.ResNet50(
        include_top=False, weights=weights, input_shape=(224, 224, 3)
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cifar_resnet50_transfer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "resnet50"), default="cnn")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)
    model = build_cnn() if args.model == "cnn" else build_resnet50()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    model.fit(
        x_train, y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {accuracy:.1%} (test loss {loss:.3f})")
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{args.model}.keras"
    model.save(path)
    print(f"Saved model to {path}")


if __name__ == "__main__":
    main()

